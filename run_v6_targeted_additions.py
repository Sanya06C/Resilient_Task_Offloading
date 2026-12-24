"""Targeted v6 fresh-seed benchmark additions resolving v5.1 critical review items.

Preserves all evidence_v2..evidence_v5 archives intact and writes strictly to
publication/evidence_v6/v6_targeted_additions.json on the locked FRESH_SEEDS_25
and FRESH_AUX_10 = {40001..40910} seeds (20 episodes/seed):

1. Static (n=25, FRESH_SEEDS_25):
   - ZeroRetrain_On_NominalFixed_EWMA and Greedy_Rule_WasteMin_EWMA across
     Normal, Medium, High, Extreme_OOD (Oracle + EWMA parity with Table III/Supp).
2. Non-Static FRESH_AUX_10 (n=10, {40001..40910}) additions:
   - Dynamic (a_day1, s_day1, R1, R3): Greedy_WasteMin (Oracle & EWMA) and
     ZeroRetrain_NomFixed (Oracle & EWMA).
   - 5.2 GHz PHY/MAC (Normal, Med, High, DynBurst, PHY_Benign): Greedy_WasteMin_EWMA
     and ZeroRetrain_NomFixed_EWMA.
   - Structural + Stale Mismatch:
       * Adversarial non-FIFO Longest-Job-First (LJF) + +-40% edge jitter across
         Greedy_Rule, Greedy_Rule_WasteMin, Binary_SafeRL, Q_Shield_ZeroRetrain,
         ZeroRetrain_NomFixed, and Q_Shield_CoTrained.
       * Greedy_Rule_WasteMin and ZeroRetrain_NomFixed across param_nominal,
         stale_3slots_audit, struct_density_jitter_30, and struct_nonfifo_sjf_edge_jitter.
   - Power (Low-TX, High-TX) & Scalability/Arrival/Deadline:
       * Greedy_Rule_WasteMin and ZeroRetrain_NomFixed (zero-shot top-2 on (40,4)/(60,6)).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import queue
import sys
from types import SimpleNamespace
import time
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

ROOT = Path(__file__).resolve().parent
PUB_DIR = ROOT / "publication"
OUT_DIR = PUB_DIR / "evidence_v6"
for p in (str(ROOT), str(PUB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting
from external_baselines import BinarySafeRLShield, project_q_values_multi_edge
from phy_mac_channel import (
    PHY_INTERFERENCE_TIERS_DBM,
    StochasticIndustrialPhyMac,
    dynamic_i_ext_from_multiplier,
    step_mec_phy_mac,
)
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from run_physical_and_scale_validation import _build_phy_dynamic_m_series, _load_fixed_ue_energy_state
from run_unified_stress_suite import (
    STRESS_CAPS,
    _build_dynamic_traffic_traces,
    _load_cotrained_qshield_models,
    _load_frozen_from_cache,
)
from run_v3_unified_experiments import _load_models_by_dir
from run_v4_validation_additions import _make_stale_snapshot, _wrap_stale_env
from run_v5_experiments import (
    FRESH_SEEDS_25,
    _agg_metrics,
    _cache_path,
    _fixed_state,
    _greedy_select,
    _greedy_with_wastemin_select,
    _reorder_queue_sjf,
)
from run_v5_fresh_aux import FRESH_AUX_10, copy_proxy_env
from shielded_qeco_trainer import DEFAULT_GAMMA_IN, make_cotrained_shield, make_zeroretrain_shield
from stats_v3 import seed_stats_v3
from stress_qeco_trainer import build_stress_qeco_obs, generate_workload

METRICS_FULL = [
    "ue_energy_j",
    "ue_energy_per_completed_task_j",
    "ue_energy_per_arrived_task_j",
    "wasted_ue_energy_fraction",
    "deadline_violation_fraction",
    "goodput_fraction",
    "offloaded_fraction",
]


def _reorder_queue_ljf(q_obj: queue.Queue) -> None:
    """Adversarial Longest-Job-First queue ordering violating Stage 2's FIFO assumption."""
    with q_obj.mutex:
        items = list(q_obj.queue)
        if len(items) > 1:
            items.sort(
                key=lambda d: float(d.get("REMAIN", d.get("SIZE", 0.0))) * float(d.get("DENS", 1.0)),
                reverse=True,
            )
            q_obj.queue.clear()
            q_obj.queue.extend(items)


# ---------------------------------------------------------------------
# 1. Static n=25 EWMA parity for ZeroRetrain_NomFixed & Greedy_WasteMin
# ---------------------------------------------------------------------

def _static_ewma_worker(args) -> dict:
    seed_idx, seed, st_name, cap, pol_name, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    mlp_model = (
        _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        if pol_name == "ZeroRetrain_On_NominalFixed_EWMA"
        else None
    )
    qs_s2 = QShieldSelector(
        lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0,
        use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=False,
    )
    qs_zero = make_zeroretrain_shield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs_s2.reset_episode()
        qs_zero.reset_episode()
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "ZeroRetrain_On_NominalFixed_EWMA":
                    ob = np.stack([build_stress_qeco_obs(env, int(u), float(Config.UE_TRAN_CAP)) for u in active])
                    qb = mlp_model.q_values_batch(ob)
                    for i, u in enumerate(active):
                        ui = int(u)
                        c_ov = est.get_capacity(ui)
                        inn_u = est.get_innovation(ui)
                        actions[ui], _ = qs_zero.select(
                            env, ui, int(np.argmax(qb[i])), q_values=qb[i],
                            capacity_override_per_sec=c_ov, capacity_innovation=inn_u,
                        )
                else:
                    for u in active:
                        ui = int(u)
                        actions[ui] = _greedy_with_wastemin_select(qs_s2, env, ui, cap_override=est.get_capacity(ui))
            env.step(actions)
            done = (env.time_count >= env.n_time)
            est.update_from_accounting(env, t)
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "stress": st_name, "policy": pol_name, **_agg_metrics(rows)}


# ---------------------------------------------------------------------
# 2. Dynamic Traces (FRESH_AUX_10)
# ---------------------------------------------------------------------

def _dyn_worker(args) -> dict:
    seed_idx, seed, sc_name, cap_series, is_per_ep, pol_name, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    use_ewma = pol_name.endswith("_EWMA")
    is_zr = pol_name.startswith("ZeroRetrain_NomFixed")
    mlp_model = (
        _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        if is_zr
        else None
    )
    qs_s2 = QShieldSelector(
        lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0,
        use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=False,
    )
    qs_zero = make_zeroretrain_shield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")

    rows = []
    cap_errors = []
    g_slot = 0
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs_s2.reset_episode()
        qs_zero.reset_episode()
        done = False
        while not done:
            t = env.time_count
            true_cap = float(cap_series[t]) if is_per_ep else float(cap_series[g_slot % len(cap_series)])
            env.tran_cap_ue[:] = true_cap * env.duration
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if is_zr:
                    ob = np.stack([build_stress_qeco_obs(env, int(u), float(Config.UE_TRAN_CAP)) for u in active])
                    qb = mlp_model.q_values_batch(ob)
                    for i, u in enumerate(active):
                        ui = int(u)
                        c_ov = est.get_capacity(ui) if use_ewma else None
                        inn_u = est.get_innovation(ui) if use_ewma else 0.0
                        actions[ui], _ = qs_zero.select(
                            env, ui, int(np.argmax(qb[i])), q_values=qb[i],
                            capacity_override_per_sec=c_ov, capacity_innovation=inn_u,
                        )
                else:
                    for u in active:
                        ui = int(u)
                        c_ov = est.get_capacity(ui) if use_ewma else None
                        actions[ui] = _greedy_with_wastemin_select(qs_s2, env, ui, cap_override=c_ov)
            _, _, done = env.step(actions)
            if use_ewma:
                est.update_from_accounting(env, t)
                cap_errors.append(abs(est.global_estimate - true_cap))
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))
    out = {"seed": seed, "scenario": sc_name, "policy": pol_name, **_agg_metrics(rows)}
    out["capacity_mae"] = float(np.mean(cap_errors)) if cap_errors else None
    return out


# ---------------------------------------------------------------------
# 3. 5.2 GHz PHY/MAC (FRESH_AUX_10)
# ---------------------------------------------------------------------

def _phy_worker(args) -> dict:
    seed_idx, seed, tier_name, m_series, pol_name, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    is_zr = pol_name.startswith("ZeroRetrain_NomFixed")
    mlp_model = (
        _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        if is_zr
        else None
    )
    qs_s2 = QShieldSelector(
        lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0,
        use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=False,
    )
    qs_zero = make_zeroretrain_shield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)
    channel = StochasticIndustrialPhyMac(n_ue=Config.N_UE, seed=seed + 55500)
    is_benign = (tier_name == "PHY_Benign")
    if is_benign:
        channel.coch_per_interferer_w = 10.0 ** (-12.5)

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")

    rows = []
    drops = 0
    g_slot = 0
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs_s2.reset_episode()
        qs_zero.reset_episode()
        channel.reset_episode(ep_seed=seed * 1000 + ep)
        if is_benign:
            channel.distances_m = channel.rng.uniform(10.0, 35.0, size=Config.N_UE)
            shadow_db = channel.rng.normal(0.0, channel.shadow_std_db, size=Config.N_UE)
            channel.path_loss_db = 46.8 + 28.0 * np.log10(channel.distances_m) + shadow_db
            channel.k_lin = np.full(Config.N_UE, 10.0 ** 0.3)
            channel.preview_instantaneous_rates(-100.0, n_tx_est=1)
        done = False
        while not done:
            t = env.time_count
            if tier_name == "PHY_Dynamic_Burst":
                i_ext = dynamic_i_ext_from_multiplier(float(m_series[g_slot % len(m_series)]))
            elif is_benign:
                i_ext = -100.0
            else:
                i_ext = PHY_INTERFERENCE_TIERS_DBM[tier_name]
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if is_zr:
                    ob = np.stack([build_stress_qeco_obs(env, int(u), float(Config.UE_TRAN_CAP)) for u in active])
                    qb = mlp_model.q_values_batch(ob)
                    for i, u in enumerate(active):
                        ui = int(u)
                        actions[ui], _ = qs_zero.select(
                            env, ui, int(np.argmax(qb[i])), q_values=qb[i],
                            capacity_override_per_sec=est.get_capacity(ui),
                            capacity_innovation=est.get_innovation(ui),
                        )
                else:
                    for u in active:
                        ui = int(u)
                        actions[ui] = _greedy_with_wastemin_select(qs_s2, env, ui, cap_override=est.get_capacity(ui))
            _, _, done, _ = step_mec_phy_mac(env, actions, channel, i_ext)
            est.update_from_accounting(env, t)
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))
        drops += channel.arq_drops
    return {"seed": seed, "tier": tier_name, "policy": pol_name, "arq_drops_per_ep": float(drops / n_ep), **_agg_metrics(rows)}


# ---------------------------------------------------------------------
# 4. Mismatch + Adversarial LJF + Stale (FRESH_AUX_10)
# ---------------------------------------------------------------------

def _mismatch_worker(args) -> dict:
    seed_idx, seed, st_name, cap, mode_name, pol_name, n_ep, cache_str = args
    fixed_meta = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())
    fixed_state = np.array(fixed_meta["ue_energy_state"], dtype=float)
    rng = np.random.default_rng(seed)
    pert_rng = np.random.default_rng(seed + 88888)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if pol_name == "Q_Shield_ZeroRetrain" else None
    nom_model = _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10] if pol_name == "ZeroRetrain_On_NominalFixed" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if pol_name == "Q_Shield_CoTrained" else None
    aligned_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10] if pol_name in ("Binary_SafeRL", "Q_Shield_NoQ_Aligned") else None

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    qs_noq = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True)
    qs_s2 = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=False)
    greedy_sel = QShieldSelector(use_q_guidance=False, use_stress_gate=False, use_waste_fallback=False, lambda_edge_balance=0.06, lambda_slack=0.0)
    bsafe = BinarySafeRLShield()

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    stale_slots = 3 if mode_name == "stale_3slots_audit" else 0
    rows = []
    n_arr_tot, n_local_tot = 0, 0
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_lstm()
        for sh in (qs_zero, qs_co, qs_noq, qs_s2, greedy_sel, bsafe):
            sh.reset_episode()
        history: list[dict] = []
        done = False
        while not done:
            t = env.time_count
            if stale_slots > 0:
                snap_cur = _make_stale_snapshot(env, fixed_meta)
                snap_cur["accounting"] = SimpleNamespace(
                    predicted_local_finish=env.accounting.predicted_local_finish.copy(),
                    predicted_tx_finish=env.accounting.predicted_tx_finish.copy(),
                )
                history.append(snap_cur)
                snap_obs = history[max(0, len(history) - 1 - stale_slots)]
                obs_env = _wrap_stale_env(env, snap_obs)
                obs_env.accounting = snap_obs["accounting"]
            else:
                obs_env = env

            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "Greedy_Rule":
                    for u in active:
                        ui = int(u)
                        act, _ = greedy_sel.select(obs_env, ui, 0, q_values=None)
                        actions[ui] = act; n_arr_tot += 1; n_local_tot += int(act == 0)
                elif pol_name == "Greedy_Rule_WasteMin":
                    for u in active:
                        ui = int(u)
                        act = _greedy_with_wastemin_select(qs_s2, obs_env, ui, cap_override=None)
                        actions[ui] = act; n_arr_tot += 1; n_local_tot += int(act == 0)
                elif pol_name == "Q_Shield_ZeroRetrain":
                    for u in active:
                        ui = int(u)
                        ob_u = np.array([
                            sz[t, ui], obs_env.t_ue_comp[ui] - t + 1, obs_env.t_ue_tran[ui] - t + 1,
                            obs_env.b_edge_comp[ui, 0], obs_env.b_edge_comp[ui, 1], obs_env.ue_energy_state[ui],
                        ], dtype=float)
                        qv = frozen_policies[ui].q_values(ob_u)
                        act, _ = qs_zero.select(obs_env, ui, int(np.argmax(qv)), q_values=qv)
                        actions[ui] = act; n_arr_tot += 1; n_local_tot += int(act == 0)
                elif pol_name == "ZeroRetrain_On_NominalFixed":
                    ob9 = np.stack([build_stress_qeco_obs(obs_env, int(u), float(Config.UE_TRAN_CAP)) for u in active])
                    qb = nom_model.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        ui = int(u)
                        act, _ = qs_zero.select(obs_env, ui, int(np.argmax(qb[i])), q_values=qb[i])
                        actions[ui] = act; n_arr_tot += 1; n_local_tot += int(act == 0)
                else:
                    mdl = cotrained_model if pol_name == "Q_Shield_CoTrained" else aligned_model
                    ob9 = np.stack([build_stress_qeco_obs(obs_env, int(u), cap) for u in active])
                    qb = mdl.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        ui = int(u)
                        a0 = int(np.argmax(qb[i]))
                        if pol_name == "Q_Shield_CoTrained":
                            act, _ = qs_co.select(obs_env, ui, a0, q_values=qb[i])
                        elif pol_name == "Q_Shield_NoQ_Aligned":
                            act, _ = qs_noq.select(obs_env, ui, a0, q_values=None)
                        else:
                            act = bsafe.select(obs_env, ui, qb[i])
                        actions[ui] = act; n_arr_tot += 1; n_local_tot += int(act == 0)

            if mode_name == "struct_density_jitter_30":
                for u in active:
                    env.arrive_task_dens[t, int(u)] = float(dn[t, int(u)] * pert_rng.uniform(0.70, 1.30))
            elif mode_name == "struct_nonfifo_sjf_edge_jitter":
                for u in range(env.n_ue):
                    _reorder_queue_sjf(env.ue_computation_queue[u])
                    for e in range(env.n_edge):
                        _reorder_queue_sjf(env.edge_computation_queue[u][e])
                for e in range(env.n_edge):
                    env.comp_cap_edge[e] = Config.EDGE_COMP_CAP * env.duration * pert_rng.uniform(0.60, 1.40)
            elif mode_name == "struct_nonfifo_ljf_edge_jitter":
                for u in range(env.n_ue):
                    _reorder_queue_ljf(env.ue_computation_queue[u])
                    for e in range(env.n_edge):
                        _reorder_queue_ljf(env.edge_computation_queue[u][e])
                for e in range(env.n_edge):
                    env.comp_cap_edge[e] = Config.EDGE_COMP_CAP * env.duration * pert_rng.uniform(0.60, 1.40)

            _, lstm, done = env.step(actions)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
        rows.append(env.accounting.summarize(env, ep))
    return {
        "seed": seed, "stress": st_name, "mode": mode_name, "policy": pol_name,
        **_agg_metrics(rows), "local_action_fraction": float(n_local_tot / max(n_arr_tot, 1)),
    }


# ---------------------------------------------------------------------
# 5. Power & Scale/Workload (FRESH_AUX_10)
# ---------------------------------------------------------------------

def _power_worker(args) -> dict:
    seed_idx, seed, pname, p_loc, p_tx, cap, pol_name, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    mlp_model = (
        _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        if pol_name == "ZeroRetrain_On_NominalFixed"
        else None
    )
    qs_zero = make_zeroretrain_shield()
    qs_s2 = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=False)
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.ue_p_comp = float(p_loc)
    env.ue_p_tran = float(p_tx)
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs_zero.reset_episode()
        qs_s2.reset_episode()
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "ZeroRetrain_On_NominalFixed":
                    ob9 = np.stack([build_stress_qeco_obs(env, int(u), float(Config.UE_TRAN_CAP)) for u in active])
                    qb = mlp_model.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        ui = int(u)
                        actions[ui], _ = qs_zero.select(env, ui, int(np.argmax(qb[i])), q_values=qb[i])
                else:
                    for u in active:
                        actions[int(u)] = _greedy_with_wastemin_select(qs_s2, env, int(u), cap_override=None)
            _, _, done = env.step(actions)
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "profile": pname, "policy": pol_name, **_agg_metrics(rows)}


def _scale_worker(args) -> dict:
    grp, lbl, nu, ne, arr_prob, d_max, cap, pol_name, seed_idx, seed, n_ep = args
    n_time = 100 + d_max
    fixed_state = _load_fixed_ue_energy_state(nu)
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng, n_time=n_time, n_ue=nu, max_delay=d_max, arrive_prob=arr_prob) for _ in range(n_ep)]
    mlp_model = (
        _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        if pol_name == "ZeroRetrain_On_NominalFixed"
        else None
    )
    qs_zero = make_zeroretrain_shield()
    qs_s2 = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=False)
    env = MEC(nu, ne, n_time, Config.N_COMPONENT, d_max)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs_zero.reset_episode()
        qs_s2.reset_episode()
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(nu, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "ZeroRetrain_On_NominalFixed":
                    for u in active:
                        ui = int(u)
                        qv = project_q_values_multi_edge(mlp_model, env, ui, float(Config.UE_TRAN_CAP))
                        actions[ui], _ = qs_zero.select(env, ui, int(np.argmax(qv)), q_values=qv)
                else:
                    for u in active:
                        actions[int(u)] = _greedy_with_wastemin_select(qs_s2, env, int(u), cap_override=None)
            _, _, done = env.step(actions)
        rows.append(env.accounting.summarize(env, ep))
    return {"group": grp, "config": lbl, "policy": pol_name, "seed": seed, **_agg_metrics(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    cpath = str(_cache_path())
    seeds25 = FRESH_SEEDS_25[:2] if args.smoke else FRESH_SEEDS_25
    seeds10 = FRESH_AUX_10[:2] if args.smoke else FRESH_AUX_10
    ep_count = 2 if args.smoke else args.episodes

    # 1. Static n=25 EWMA extras
    st_pols = ("ZeroRetrain_On_NominalFixed_EWMA", "Greedy_Rule_WasteMin_EWMA")
    st_tasks = [(si, sd, st, STRESS_CAPS[st], pol, ep_count) for st in ("Normal", "Medium", "High", "Extreme_OOD") for pol in st_pols for si, sd in enumerate(seeds25)]
    print(f"[1/5 Static n=25 EWMA extras] {len(st_tasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        st_recs = list(pool.map(_static_ewma_worker, st_tasks))
    st_sum = {}
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        st_sum[st] = {}
        for pol in st_pols:
            sub = sorted([r for r in st_recs if r["stress"] == st and r["policy"] == pol], key=lambda x: seeds25.index(x["seed"]))
            st_sum[st][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in METRICS_FULL}

    # 2. Dynamic FRESH_AUX_10
    dyn_data = _build_dynamic_traffic_traces()
    r1_series = np.full(Config.N_TIME, 14.0); r1_series[35:75] = STRESS_CAPS["High"]
    osc_pat = [14.0, 5.0, 11.0, 4.5, 13.0, 6.0, 14.0, 5.5]
    r3_series = np.array([osc_pat[(t // 15) % len(osc_pat)] for t in range(Config.N_TIME)], dtype=float)
    dyn_scens = {
        "a_day1_validation_burst": (dyn_data["traces"]["a_day1_validation_burst"], False),
        "s_day1_validation_burst": (dyn_data["traces"]["s_day1_validation_burst"], False),
        "R1_StepDrop": (r1_series, True),
        "R3_AdversarialOsc": (r3_series, True),
    }
    dyn_pols = ("Greedy_WasteMin_Oracle", "Greedy_WasteMin_EWMA", "ZeroRetrain_NomFixed_Oracle", "ZeroRetrain_NomFixed_EWMA")
    dyn_tasks = [(si, sd, sc, tr, is_ep, pol, ep_count) for sc, (tr, is_ep) in dyn_scens.items() for pol in dyn_pols for si, sd in enumerate(seeds10)]
    print(f"[2/5 Dynamic FRESH_AUX_10 extras] {len(dyn_tasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        dyn_recs = list(pool.map(_dyn_worker, dyn_tasks))
    dyn_sum = {}
    for sc in dyn_scens:
        dyn_sum[sc] = {}
        for pol in dyn_pols:
            sub = sorted([r for r in dyn_recs if r["scenario"] == sc and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
            dyn_sum[sc][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in METRICS_FULL}
            if sub[0]["capacity_mae"] is not None:
                dyn_sum[sc][pol]["capacity_mae"] = seed_stats_v3([r["capacity_mae"] for r in sub])

    # 3. PHY/MAC FRESH_AUX_10
    m_series = _build_phy_dynamic_m_series()
    phy_tiers = ("PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst", "PHY_Benign")
    phy_pols = ("Greedy_WasteMin_EWMA", "ZeroRetrain_NomFixed_EWMA")
    phy_tasks = [(si, sd, tr, m_series, pol, ep_count) for tr in phy_tiers for pol in phy_pols for si, sd in enumerate(seeds10)]
    print(f"[3/5 PHY/MAC FRESH_AUX_10 extras] {len(phy_tasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        phy_recs = list(pool.map(_phy_worker, phy_tasks))
    phy_sum = {}
    for tr in phy_tiers:
        phy_sum[tr] = {}
        for pol in phy_pols:
            sub = sorted([r for r in phy_recs if r["tier"] == tr and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
            phy_sum[tr][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in METRICS_FULL + ["arq_drops_per_ep"]}

    # 4. Mismatch + Adversarial LJF (FRESH_AUX_10)
    mm_modes = [
        ("param_nominal", ["Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed"]),
        ("stale_3slots_audit", ["Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed"]),
        ("struct_density_jitter_30", ["Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed"]),
        ("struct_nonfifo_sjf_edge_jitter", ["Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed"]),
        ("struct_nonfifo_ljf_edge_jitter", [
            "Greedy_Rule", "Greedy_Rule_WasteMin", "Binary_SafeRL",
            "Q_Shield_ZeroRetrain", "ZeroRetrain_On_NominalFixed", "Q_Shield_CoTrained",
        ]),
    ]
    mm_tasks = [(si, sd, st, STRESS_CAPS[st], md, pol, ep_count, cpath) for md, pols in mm_modes for st in ("Medium", "High") for pol in pols for si, sd in enumerate(seeds10)]
    print(f"[4/5 Mismatch + Adversarial LJF FRESH_AUX_10] {len(mm_tasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        mm_recs = list(pool.map(_mismatch_worker, mm_tasks))
    mm_sum = {}
    for md, pols in mm_modes:
        mm_sum[md] = {}
        for st in ("Medium", "High"):
            mm_sum[md][st] = {}
            for pol in pols:
                sub = sorted([r for r in mm_recs if r["mode"] == md and r["stress"] == st and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
                mm_sum[md][st][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "ue_energy_per_arrived_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction", "local_action_fraction")}

    # 5. Power + Scalability/Workload (FRESH_AUX_10)
    med_cap = STRESS_CAPS["Medium"]
    pwr_profs = (("LowTX_EdgeFriendly", 2.5, 1.2), ("HighTX_PowerAmp", 1.5, 3.5))
    ext_pols = ("Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed")
    pw_tasks = [(si, sd, pn, pl, pt, med_cap, pol, ep_count) for pn, pl, pt in pwr_profs for pol in ext_pols for si, sd in enumerate(seeds10)]
    sc_cfgs = (
        ("scale", "UE20_E2", 20, 2, 0.30, 10), ("scale", "UE40_E4", 40, 4, 0.30, 10),
        ("scale", "UE60_E6", 60, 6, 0.30, 10), ("scale", "UE40_E2", 40, 2, 0.30, 10),
        ("arrival", "p_0.20", 20, 2, 0.20, 10), ("arrival", "p_0.45", 20, 2, 0.45, 10),
        ("deadline", "Dmax_8", 20, 2, 0.30, 8), ("deadline", "Dmax_14", 20, 2, 0.30, 14),
    )
    sc_tasks = [(grp, lbl, nu, ne, pr, dm, med_cap, pol, si, sd, ep_count) for grp, lbl, nu, ne, pr, dm in sc_cfgs for pol in ext_pols for si, sd in enumerate(seeds10)]
    print(f"[5/5 Power & Scale/Workload FRESH_AUX_10] {len(pw_tasks)}+{len(sc_tasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pw_recs = list(pool.map(_power_worker, pw_tasks))
        sc_recs = list(pool.map(_scale_worker, sc_tasks))
    pw_sum = {pn: {pol: {m: seed_stats_v3([r[m] for r in sorted([x for x in pw_recs if x["profile"] == pn and x["policy"] == pol], key=lambda y: seeds10.index(y["seed"]))]) for m in METRICS_FULL[:5]} for pol in ext_pols} for pn, _, _ in pwr_profs}
    sc_sum = {}
    for grp, lbl, nu, ne, pr, dm in sc_cfgs:
        sc_sum.setdefault(grp, {})[lbl] = {"n_ue": nu, "n_edge": ne, "arrive_prob": pr, "d_max": dm, "Medium": {}}
        for pol in ext_pols:
            sub = sorted([r for r in sc_recs if r["group"] == grp and r["config"] == lbl and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
            sc_sum[grp][lbl]["Medium"][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in METRICS_FULL[:5]}

    out = {
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "n_seeds_static": len(seeds25),
        "n_seeds_aux": len(seeds10),
        "episodes_per_seed": ep_count,
        "static_ewma_extras_n25": st_sum,
        "dynamic_extras_fresh10": dyn_sum,
        "phy_mac_extras_fresh10": phy_sum,
        "mismatch_ljf_and_extras_fresh10": mm_sum,
        "power_extras_fresh10": pw_sum,
        "scale_workload_extras_fresh10": sc_sum,
    }
    if not args.smoke:
        (OUT_DIR / "v6_targeted_additions.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== V6 TARGETED ADDITIONS COMPLETE in {round(time.perf_counter() - t_all, 2)}s ===")


if __name__ == "__main__":
    main()
