"""Fresh-seed confirmatory & auxiliary evaluation additions (v5.1).

Preserves all prior evidence_v2/, evidence_v3/, evidence_v4/, and earlier
evidence_v5/*.json archives intact and produces:
1. publication/evidence_v5/normal_wastemin_extras_n25_v5.json
   - Populates Normal (C=14.0) on FRESH_SEEDS_25 for EDF_Crossover_WasteMin,
     Greedy_Rule_WasteMin, and ZeroRetrain_On_NominalFixed.
2. publication/evidence_v5/matched_pareto_n25_v5.json
   - Full n=25 fresh-seed matched-backbone & matched-seed Pareto comparison at
     High (6.33) and Extreme-OOD (4.50) across:
       * CoTrained + QShield(p_ret in {0, 0.25, 0.50, 0.65, 0.75, 1.0})
       * CoTrained + BinarySafeRL (matched-backbone Binary-SafeRL ablation)
       * StressAligned + QShield(p_ret in {0, 0.25, 0.50, 0.65, 0.75, 1.0})
       * StressAligned + BinarySafeRL (standard Binary-SafeRL baseline)
3. publication/evidence_v5/auxiliary_fresh10_v5.json
   - Evaluates Dynamic traces, 5.2 GHz PHY/MAC + Beacon-Drop + PHY_Benign,
     Parametric + Structural + Stale-Queue mismatch, Power profiles, Cell
     Scalability / Arrival / Deadline sweeps, and Traffic-Proxy alpha sweeps on
     10 completely fresh unseen workload seeds FRESH_AUX_10 = {40001..40910}
     cycled over the 10 trained DRL checkpoints (seed_idx % 10).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import queue
import sys
import time
from types import SimpleNamespace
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
OUT_DIR = PUB_DIR / "evidence_v5"
for p in (str(ROOT), str(PUB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate
from external_baselines import BinarySafeRLShield, LyapunovDPPController, project_q_values_multi_edge
from phy_mac_channel import (
    PHY_INTERFERENCE_TIERS_DBM,
    StochasticIndustrialPhyMac,
    dynamic_i_ext_from_multiplier,
    step_mec_phy_mac,
)
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from run_physical_and_scale_validation import _build_phy_dynamic_m_series, _load_fixed_ue_energy_state
from run_unified_stress_suite import STRESS_CAPS, _build_dynamic_traffic_traces, _load_cotrained_qshield_models, _load_frozen_from_cache
from run_v3_unified_experiments import _greedy_select, _load_models_by_dir
from run_v4_validation_additions import EDFCrossoverHeuristic, _make_stale_snapshot, _wrap_stale_env
from run_v5_experiments import (
    FRESH_SEEDS_25,
    _agg_metrics,
    _cache_path,
    _edf_waste_fallback_select,
    _eval_fresh_static_worker,
    _fixed_state,
    _greedy_with_wastemin_select,
    _reorder_queue_sjf,
)
from shielded_qeco_trainer import DEFAULT_GAMMA_IN, make_cotrained_shield, make_zeroretrain_shield
from stats_v3 import seed_stats_v3
from stress_qeco_trainer import build_stress_qeco_obs, generate_workload

FRESH_AUX_10 = [40001 + i * 101 for i in range(10)]


# ---------------------------------------------------------------------
# 2. Matched-Backbone n=25 Pareto Worker
# ---------------------------------------------------------------------

def _eval_matched_pareto_worker(args) -> dict:
    seed_idx, seed, st_name, cap, variant, pval, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    ret_rng = np.random.default_rng(seed + 4444)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    if variant.startswith("CoTr_"):
        model = _load_cotrained_qshield_models()[seed_idx % 10]
        qs = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    else:
        model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
        qs = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)

    bsafe = BinarySafeRLShield()
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    is_binary_mode = variant.endswith("_BinarySafeRL")
    p_ret = float(pval)
    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs.reset_episode()
        bsafe.reset_episode()
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                ob = np.stack([build_stress_qeco_obs(env, int(u), cap) for u in active])
                qb = model.q_values_batch(ob)
                for i, u in enumerate(active):
                    ui = int(u)
                    if is_binary_mode:
                        actions[ui] = bsafe.select(env, ui, qb[i], capacity_override_per_sec=None)
                    else:
                        a0 = int(np.argmax(qb[i]))
                        sel_act, dec = qs.select(env, ui, a0, q_values=qb[i])
                        if p_ret > 0.0 and dec is not None and (not any(dec["feasible_mask"])):
                            if ret_rng.random() < p_ret:
                                sel_act = a0
                        actions[ui] = sel_act
            _, _, done = env.step(actions)
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "stress": st_name, "variant": variant, "param": float(pval), **_agg_metrics(rows)}


# ---------------------------------------------------------------------
# 3C. Fresh Dynamic Trace Worker (matches run_v3_unified_experiments)
# ---------------------------------------------------------------------

def _eval_dyn_fresh_worker(args) -> dict:
    seed_idx, seed, sc_name, cap_series, is_per_ep, pol_name, n_ep, cache_str = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = None
    mlp_model = None
    mlp_obs_cap_fixed = None
    if pol_name in ("Q_Shield_ZeroRetrain_Oracle", "Q_Shield_ZeroRetrain_EWMA"):
        frozen_policies = _load_frozen_from_cache(Path(cache_str))
    elif pol_name == "Nominal_QECO_Fixed":
        mlp_model = _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        mlp_obs_cap_fixed = float(Config.UE_TRAN_CAP)
    elif pol_name in ("Stress_QECO_Aligned_Oracle", "Binary_SafeRL_Oracle"):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif pol_name == "CMDP_DRL_Oracle":
        mlp_model = _load_models_by_dir("cmdp_drl_checkpoints", "cmdp_drl.npz")[seed_idx % 10]
    elif pol_name in ("Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_EWMA"):
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    lyap_ctrl = LyapunovDPPController(n_ue=Config.N_UE, v_lyap=10.0, beta_z=4.0, eps_dpp=0.05)
    bin_shield = BinarySafeRLShield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)
    use_ewma = pol_name.endswith("_EWMA")

    rows = []
    cap_errors = []
    g_slot = 0
    rec_step = (sc_name == "R1_StepDrop" and pol_name == "Q_Shield_CoTrained_EWMA")
    st_true = np.zeros(Config.N_TIME, dtype=float)
    st_est = np.zeros(Config.N_TIME, dtype=float)
    st_inn = np.zeros(Config.N_TIME, dtype=float)
    for ep, (sz, dn) in enumerate(workloads):
        obs, lstm = env.reset(sz.copy(), dn.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_lstm()
        qs_zero.reset_episode()
        qs_co.reset_episode()
        lyap_ctrl.reset_episode(env.n_ue)
        bin_shield.reset_episode()
        done = False
        while not done:
            t = env.time_count
            true_cap = float(cap_series[t]) if is_per_ep else float(cap_series[g_slot % len(cap_series)])
            env.tran_cap_ue[:] = true_cap * env.duration
            actions = np.zeros(env.n_ue, dtype=int)
            q_vecs = {}
            active = np.flatnonzero(sz[t] > 0)

            if frozen_policies is not None:
                for u in active:
                    u = int(u)
                    if np.sum(obs[u]) != 0:
                        qv = frozen_policies[u].q_values(obs[u])
                        q_vecs[u] = qv
                        actions[u] = int(np.argmax(qv))
            elif mlp_model is not None and len(active) > 0:
                if mlp_obs_cap_fixed is not None:
                    c_list = [mlp_obs_cap_fixed for _ in active]
                elif use_ewma:
                    c_list = [est.get_capacity(int(u)) for u in active]
                else:
                    c_list = [true_cap for _ in active]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active, c_list)])
                qb = mlp_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    ui = int(u)
                    q_vecs[ui] = qb[i]
                    actions[ui] = int(np.argmax(qb[i]))

            for u in active:
                u = int(u)
                c_ov = est.get_capacity(u) if use_ewma else None
                inn_u = est.get_innovation(u) if use_ewma else 0.0
                if pol_name == "EDF_Crossover":
                    actions[u] = EDFCrossoverHeuristic.select_action(env, u, true_cap)
                elif pol_name in ("Greedy_Oracle", "Greedy_EWMA"):
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=c_ov)
                elif pol_name == "Lyapunov_DPP_Oracle":
                    actions[u] = lyap_ctrl.select(env, u, capacity_override_per_sec=None)
                elif pol_name == "Binary_SafeRL_Oracle":
                    actions[u] = bin_shield.select(env, u, q_vecs[u], capacity_override_per_sec=None)
                elif pol_name in ("Q_Shield_ZeroRetrain_Oracle", "Q_Shield_ZeroRetrain_EWMA"):
                    actions[u], _ = qs_zero.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=c_ov, capacity_innovation=inn_u)
                elif pol_name in ("Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_EWMA"):
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=c_ov, capacity_innovation=inn_u)

            obs, lstm, done = env.step(actions)
            if pol_name == "Lyapunov_DPP_Oracle":
                lyap_ctrl.update_virtual_queues(env)
            if use_ewma:
                est.update_from_accounting(env, t)
                cap_errors.append(abs(est.global_estimate - true_cap))
                if rec_step:
                    st_true[t] += true_cap
                    st_est[t] += est.global_estimate
                    st_inn[t] += float(np.mean(est.innovations))
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))
    out = {"seed": seed, "scenario": sc_name, "policy": pol_name, **_agg_metrics(rows)}
    out["capacity_mae"] = float(np.mean(cap_errors)) if cap_errors else None
    if rec_step:
        out["step_track_true"] = (st_true / n_ep).tolist()
        out["step_track_est"] = (st_est / n_ep).tolist()
        out["step_track_inn"] = (st_inn / n_ep).tolist()
    return out


# ---------------------------------------------------------------------
# 3D. Fresh 5.2 GHz PHY/MAC Worker (all 13 Table IX policies + Benign + Drop)
# ---------------------------------------------------------------------

def _eval_phy_fresh_worker(args) -> dict:
    seed_idx, seed, tier_name, m_series, pol_name, drop_prob, n_ep, cache_str = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = None
    mlp_model = None
    mlp_fixed_cap = None
    if pol_name == "Q_Shield_ZeroRetrain_EWMA":
        frozen_policies = _load_frozen_from_cache(Path(cache_str))
    elif pol_name == "Nominal_QECO_Fixed_EWMA":
        mlp_model = _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        mlp_fixed_cap = float(Config.UE_TRAN_CAP)
    elif pol_name in (
        "Stress_QECO_Aligned_EWMA", "Binary_SafeRL_EWMA",
        "Q_Shield_NoQ_Aligned_EWMA", "Q_Shield_NoQ_Aligned_RawCSI",
    ):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif pol_name == "CMDP_DRL_EWMA":
        mlp_model = _load_models_by_dir("cmdp_drl_checkpoints", "cmdp_drl.npz")[seed_idx % 10]
    elif pol_name in ("Q_Shield_CoTrained_EWMA", "Q_Shield_CoTrained_OraclePHY"):
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")

    qs_noq = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True)
    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    lyap_ctrl = LyapunovDPPController(n_ue=Config.N_UE, v_lyap=10.0, beta_z=4.0, eps_dpp=0.05)
    bin_shield = BinarySafeRLShield()

    drop_rng = np.random.default_rng(seed + 77700 + int(round(drop_prob * 1000)))
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP, beacon_drop_prob=drop_prob, rng=drop_rng)
    channel = StochasticIndustrialPhyMac(n_ue=Config.N_UE, seed=seed + 55500)
    is_benign = (tier_name == "PHY_Benign")
    if is_benign:
        channel.coch_per_interferer_w = 10.0 ** (-12.5)
    is_raw_csi = pol_name.endswith("_RawCSI") or pol_name == "Q_Shield_CoTrained_OraclePHY"

    rows = []
    drops = 0
    g_slot = 0
    for ep, (sz, dn) in enumerate(workloads):
        obs, lstm = env.reset(sz.copy(), dn.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_lstm()
        for sh in (qs_noq, qs_zero, qs_co, bin_shield):
            sh.reset_episode()
        lyap_ctrl.reset_episode(env.n_ue)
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

            inst_rates = None
            if is_raw_csi:
                n_tx_est = max(int(np.sum(env.edge_ue_m)), 1)
                inst_rates = np.clip(channel.preview_instantaneous_rates(i_ext, n_tx_est=n_tx_est), 1.0, 28.0)

            actions = np.zeros(env.n_ue, dtype=int)
            q_vecs = {}
            active = np.flatnonzero(sz[t] > 0)
            if frozen_policies is not None:
                for u in active:
                    u = int(u)
                    if np.sum(obs[u]) != 0:
                        qv = frozen_policies[u].q_values(obs[u])
                        q_vecs[u] = qv
                        actions[u] = int(np.argmax(qv))
            elif mlp_model is not None and len(active) > 0:
                c_list = [mlp_fixed_cap if mlp_fixed_cap is not None else (float(inst_rates[int(u)]) if is_raw_csi else est.get_capacity(int(u))) for u in active]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active, c_list)])
                qb = mlp_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    ui = int(u)
                    q_vecs[ui] = qb[i]
                    actions[ui] = int(np.argmax(qb[i]))

            for u in active:
                u = int(u)
                c_in = float(inst_rates[u]) if is_raw_csi else est.get_capacity(u)
                inn_u = 0.0 if is_raw_csi else est.get_innovation(u)
                if pol_name in ("Greedy_Rule_EWMA", "Greedy_Rule_RawCSI"):
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=c_in)
                elif pol_name == "Lyapunov_DPP_EWMA":
                    actions[u] = lyap_ctrl.select(env, u, capacity_override_per_sec=c_in)
                elif pol_name == "Binary_SafeRL_EWMA":
                    actions[u] = bin_shield.select(env, u, q_vecs[u], capacity_override_per_sec=c_in)
                elif pol_name in ("Q_Shield_NoQ_Aligned_EWMA", "Q_Shield_NoQ_Aligned_RawCSI"):
                    actions[u], _ = qs_noq.select(env, u, actions[u], q_values=None, capacity_override_per_sec=c_in, capacity_innovation=inn_u)
                elif pol_name == "Q_Shield_ZeroRetrain_EWMA":
                    actions[u], _ = qs_zero.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=c_in, capacity_innovation=inn_u)
                elif pol_name in ("Q_Shield_CoTrained_EWMA", "Q_Shield_CoTrained_OraclePHY"):
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=c_in, capacity_innovation=inn_u)

            obs, lstm, done, _ = step_mec_phy_mac(env, actions, channel, i_ext)
            if pol_name == "Lyapunov_DPP_EWMA":
                lyap_ctrl.update_virtual_queues(env)
            est.update_from_accounting(env, t)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))
        drops += channel.arq_drops
    return {"seed": seed, "tier": tier_name, "policy": pol_name, "drop_prob": drop_prob, "arq_drops_per_ep": float(drops / n_ep), **_agg_metrics(rows)}


# ---------------------------------------------------------------------
# 3E. Fresh Parametric + Structural + Stale Mismatch Worker
# ---------------------------------------------------------------------

def _eval_mismatch_fresh_worker(args) -> dict:
    seed_idx, seed, st_name, cap, mode_name, pol_name, n_ep, cache_str = args
    fixed_meta = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())
    fixed_state = np.array(fixed_meta["ue_energy_state"], dtype=float)
    rng = np.random.default_rng(seed)
    pert_rng = np.random.default_rng(seed + 88888)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if pol_name == "Q_Shield_ZeroRetrain" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if pol_name == "Q_Shield_CoTrained" else None
    aligned_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10] if pol_name in ("Binary_SafeRL", "Q_Shield_NoQ_Aligned") else None

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    qs_noq = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True)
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
        for sh in (qs_zero, qs_co, qs_noq, greedy_sel, bsafe):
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

            if mode_name == "param_edge_cap_0.5x":
                proxy_env = copy_proxy_env(obs_env, fixed_meta, edge_cap_scale=0.50)
            elif mode_name == "param_conc_plus4":
                proxy_env = copy_proxy_env(obs_env, fixed_meta, conc_delta=4)
            else:
                proxy_env = obs_env

            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "Greedy_Rule":
                    for u in active:
                        ui = int(u)
                        act, _ = greedy_sel.select(proxy_env, ui, 0, q_values=None)
                        actions[ui] = act
                        n_arr_tot += 1
                        n_local_tot += int(act == 0)
                elif pol_name == "Q_Shield_ZeroRetrain":
                    for u in active:
                        ui = int(u)
                        ob_u = np.array([
                            sz[t, ui], proxy_env.t_ue_comp[ui] - t + 1, proxy_env.t_ue_tran[ui] - t + 1,
                            proxy_env.b_edge_comp[ui, 0], proxy_env.b_edge_comp[ui, 1], proxy_env.ue_energy_state[ui],
                        ], dtype=float)
                        qv = frozen_policies[ui].q_values(ob_u)
                        act, _ = qs_zero.select(proxy_env, ui, int(np.argmax(qv)), q_values=qv)
                        actions[ui] = act
                        n_arr_tot += 1
                        n_local_tot += int(act == 0)
                else:
                    mdl = cotrained_model if pol_name == "Q_Shield_CoTrained" else aligned_model
                    ob9 = np.stack([build_stress_qeco_obs(proxy_env, int(u), cap) for u in active])
                    qb = mdl.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        ui = int(u)
                        a0 = int(np.argmax(qb[i]))
                        if pol_name == "Q_Shield_CoTrained":
                            act, _ = qs_co.select(proxy_env, ui, a0, q_values=qb[i])
                        elif pol_name == "Q_Shield_NoQ_Aligned":
                            act, _ = qs_noq.select(proxy_env, ui, a0, q_values=None)
                        else:
                            act = bsafe.select(proxy_env, ui, qb[i])
                        actions[ui] = act
                        n_arr_tot += 1
                        n_local_tot += int(act == 0)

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

            _, lstm, done = env.step(actions)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
        rows.append(env.accounting.summarize(env, ep))
    return {
        "seed": seed, "stress": st_name, "mode": mode_name, "policy": pol_name,
        **_agg_metrics(rows), "local_action_fraction": float(n_local_tot / max(n_arr_tot, 1)),
    }


def copy_proxy_env(env: MEC, fixed_meta: dict, edge_cap_scale: float = 1.0, conc_delta: int = 0):
    snap = _make_stale_snapshot(env, fixed_meta)
    snap["comp_cap_edge"] = env.comp_cap_edge * float(edge_cap_scale)
    snap["edge_ue_m"] = np.clip(env.edge_ue_m + conc_delta, 0.0, float(env.n_ue))
    p = _wrap_stale_env(env, snap)
    p.accounting = SimpleNamespace(
        predicted_local_finish=env.accounting.predicted_local_finish.copy(),
        predicted_tx_finish=env.accounting.predicted_tx_finish.copy(),
    )
    return p


# ---------------------------------------------------------------------
# 3F. Fresh Power Profiles, Alpha Sweep, & Scale/Workload Workers
# ---------------------------------------------------------------------

def _eval_power_fresh_worker(args) -> dict:
    seed_idx, seed, pname, p_loc, p_tx, cap, pol_name, n_ep, cache_str = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if pol_name == "Q_Shield_ZeroRetrain" else None
    mlp_model = None
    if pol_name in ("Stress_QECO_Aligned", "Binary_SafeRL"):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif pol_name == "Q_Shield_CoTrained":
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.ue_p_comp = float(p_loc)
    env.ue_p_tran = float(p_tx)
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    greedy = QShieldSelector(use_q_guidance=False, use_stress_gate=False, use_waste_fallback=False, lambda_edge_balance=0.06, lambda_slack=0.0)
    bsafe = BinarySafeRLShield()

    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        obs, lstm = env.reset(sz.copy(), dn.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_lstm()
        for sh in (qs_zero, qs_co, greedy, bsafe):
            sh.reset_episode()
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "Always_Local":
                    pass
                elif pol_name == "Greedy_Rule":
                    for u in active:
                        actions[int(u)], _ = greedy.select(env, int(u), 0, q_values=None)
                elif pol_name == "Q_Shield_ZeroRetrain":
                    for u in active:
                        ui = int(u)
                        qv = frozen_policies[ui].q_values(obs[ui])
                        actions[ui], _ = qs_zero.select(env, ui, int(np.argmax(qv)), q_values=qv)
                else:
                    ob9 = np.stack([build_stress_qeco_obs(env, int(u), cap) for u in active])
                    qb = mlp_model.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        ui = int(u)
                        if pol_name == "Stress_QECO_Aligned":
                            actions[ui] = int(np.argmax(qb[i]))
                        elif pol_name == "Binary_SafeRL":
                            actions[ui] = bsafe.select(env, ui, qb[i])
                        else:
                            actions[ui], _ = qs_co.select(env, ui, int(np.argmax(qb[i])), q_values=qb[i])
            obs, lstm, done = env.step(actions)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "profile": pname, "policy": pol_name, **_agg_metrics(rows)}


def _eval_scale_fresh_worker(args) -> dict:
    grp, lbl, nu, ne, arr_prob, d_max, cap, pol_name, seed_idx, seed, n_ep = args
    n_time = 100 + d_max
    fixed_state = _load_fixed_ue_energy_state(nu)
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng, n_time=n_time, n_ue=nu, max_delay=d_max, arrive_prob=arr_prob) for _ in range(n_ep)]

    mlp_model = None
    if pol_name in ("Stress_QECO_Aligned", "Binary_SafeRL"):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif pol_name == "Q_Shield_CoTrained":
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(nu, ne, n_time, Config.N_COMPONENT, d_max)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    qs_noq = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True)
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    lyap = LyapunovDPPController(n_ue=nu, v_lyap=10.0, beta_z=4.0, eps_dpp=0.05)
    bsafe = BinarySafeRLShield()

    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        for sh in (qs_noq, qs_co, bsafe):
            sh.reset_episode()
        lyap.reset_episode(nu)
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(nu, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            q_vecs = {}
            if mlp_model is not None and len(active) > 0:
                for u in active:
                    ui = int(u)
                    qv = project_q_values_multi_edge(mlp_model, env, ui, cap)
                    q_vecs[ui] = qv
                    actions[ui] = int(np.argmax(qv))
            for u in active:
                ui = int(u)
                if pol_name == "Greedy_Rule":
                    actions[ui] = _greedy_select(qs_co, env, ui, cap_override=None)
                elif pol_name == "Lyapunov_DPP":
                    actions[ui] = lyap.select(env, ui, capacity_override_per_sec=None)
                elif pol_name == "Binary_SafeRL":
                    actions[ui] = bsafe.select(env, ui, q_vecs[ui], capacity_override_per_sec=None)
                elif pol_name == "Q_Shield_NoQ":
                    actions[ui], _ = qs_noq.select(env, ui, 0, q_values=None)
                elif pol_name == "Q_Shield_CoTrained":
                    actions[ui], _ = qs_co.select(env, ui, actions[ui], q_values=q_vecs.get(ui))
            _, _, done = env.step(actions)
            if pol_name == "Lyapunov_DPP":
                lyap.update_virtual_queues(env)
        rows.append(env.accounting.summarize(env, ep))
    return {"group": grp, "config": lbl, "policy": pol_name, "seed": seed, **_agg_metrics(rows)}


def _eval_alpha_fresh_worker(args) -> dict:
    seed_idx, seed, alpha_val, cap_series, pol_name, n_ep, cache_str = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if pol_name == "Q_Shield_ZeroRetrain_EWMA" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if pol_name == "Q_Shield_CoTrained_EWMA" else None
    aligned_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10] if pol_name in ("Stress_Aligned_EWMA", "Binary_SafeRL_EWMA") else None

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    greedy_sel = QShieldSelector(use_q_guidance=False, use_stress_gate=False, use_waste_fallback=False, lambda_edge_balance=0.06, lambda_slack=0.0)
    bsafe = BinarySafeRLShield()

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")
    est = OnlineCapacityEstimator(n_ue=env.n_ue, initial_capacity=Config.UE_TRAN_CAP)

    rows = []
    g_slot = 0
    for ep, (sz, dn) in enumerate(workloads):
        obs, lstm = env.reset(sz.copy(), dn.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_lstm()
        for sh in (qs_zero, qs_co, greedy_sel, bsafe):
            sh.reset_episode()
        est = OnlineCapacityEstimator(n_ue=env.n_ue, initial_capacity=Config.UE_TRAN_CAP)
        done = False
        while not done:
            t = env.time_count
            true_cap = float(cap_series[g_slot % len(cap_series)])
            env.tran_cap_ue[:] = true_cap * env.duration
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "Greedy_Rule_EWMA":
                    for u in active:
                        ui = int(u)
                        actions[ui], _ = greedy_sel.select(env, ui, 0, q_values=None, capacity_override_per_sec=est.get_capacity(ui))
                elif pol_name == "Q_Shield_ZeroRetrain_EWMA":
                    for u in active:
                        ui = int(u)
                        qv = frozen_policies[ui].q_values(obs[ui])
                        actions[ui], _ = qs_zero.select(env, ui, int(np.argmax(qv)), q_values=qv, capacity_override_per_sec=est.get_capacity(ui), capacity_innovation=est.get_innovation(ui))
                else:
                    mdl = cotrained_model if pol_name == "Q_Shield_CoTrained_EWMA" else aligned_model
                    ob9 = np.stack([build_stress_qeco_obs(env, int(u), est.get_capacity(int(u))) for u in active])
                    qb = mdl.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        ui = int(u)
                        c_in, inn_u = est.get_capacity(ui), est.get_innovation(ui)
                        if pol_name == "Q_Shield_CoTrained_EWMA":
                            actions[ui], _ = qs_co.select(env, ui, int(np.argmax(qb[i])), q_values=qb[i], capacity_override_per_sec=c_in, capacity_innovation=inn_u)
                        elif pol_name == "Binary_SafeRL_EWMA":
                            actions[ui] = bsafe.select(env, ui, qb[i], capacity_override_per_sec=c_in)
                        else:
                            actions[ui] = int(np.argmax(qb[i]))
            obs, lstm, done = env.step(actions)
            est.update_from_accounting(env, t)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "alpha": round(float(alpha_val), 3), "policy": pol_name, **_agg_metrics(rows)}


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
    metrics_full = [
        "ue_energy_j", "ue_energy_per_completed_task_j", "ue_energy_per_arrived_task_j",
        "wasted_ue_energy_fraction", "deadline_violation_fraction", "goodput_fraction", "offloaded_fraction",
    ]

    # 1. Normal (14.0) Waste-Min additions (n=25)
    ntasks = [(si, sd, "Normal", STRESS_CAPS["Normal"], pol, ep_count, cpath)
              for pol in ("EDF_Crossover_WasteMin", "Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed")
              for si, sd in enumerate(seeds25)]
    print(f"[1/6 Normal WasteMin n=25] {len(ntasks)} tasks...", flush=True)
    nrecs = list(ProcessPoolExecutor(max_workers=args.workers).map(_eval_fresh_static_worker, ntasks)) if False else []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        nrecs = list(pool.map(_eval_fresh_static_worker, ntasks))
    norm_out = {"Normal": {}}
    for pol in ("EDF_Crossover_WasteMin", "Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed"):
        sub = sorted([r for r in nrecs if r["policy"] == pol], key=lambda x: seeds25.index(x["seed"]))
        norm_out["Normal"][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics_full}
    if not args.smoke:
        (OUT_DIR / "normal_wastemin_extras_n25_v5.json").write_text(json.dumps({"n_seeds": len(seeds25), "seeds": seeds25, "summary": norm_out}, indent=2), encoding="utf-8")

    # 2. Matched-Backbone Pareto n=25 (High & Extreme-OOD)
    variants_p = [
        ("CoTr_QShield", (0.0, 0.25, 0.50, 0.65, 0.75, 1.0)),
        ("CoTr_BinarySafeRL", (1.0,)),
        ("StressAl_QShield", (0.0, 0.25, 0.50, 0.65, 0.75, 1.0)),
        ("StressAl_BinarySafeRL", (1.0,)),
    ]
    ptasks = [
        (si, sd, st, STRESS_CAPS[st], var, pval, ep_count)
        for st in ("High", "Extreme_OOD")
        for var, pvals in variants_p
        for pval in pvals
        for si, sd in enumerate(seeds25)
    ]
    print(f"[2/6 Matched-Backbone Pareto n=25] {len(ptasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        precs = list(pool.map(_eval_matched_pareto_worker, ptasks))
    par_out = {"n_seeds": len(seeds25), "seeds": seeds25, "summary": {}}
    for st in ("High", "Extreme_OOD"):
        par_out["summary"][st] = {}
        for var, pvals in variants_p:
            par_out["summary"][st][var] = {}
            for pval in pvals:
                sub = sorted([r for r in precs if r["stress"] == st and r["variant"] == var and abs(r["param"] - pval) < 1e-9], key=lambda x: seeds25.index(x["seed"]))
                par_out["summary"][st][var][f"{pval:.2f}"] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics_full[:5]}
    if not args.smoke:
        (OUT_DIR / "matched_pareto_n25_v5.json").write_text(json.dumps(par_out, indent=2), encoding="utf-8")

    # 3. Dynamic Traces on FRESH_AUX_10
    dyn_data = _build_dynamic_traffic_traces()
    r1_series = np.full(Config.N_TIME, 14.0)
    r1_series[35:75] = STRESS_CAPS["High"]
    osc_pat = [14.0, 5.0, 11.0, 4.5, 13.0, 6.0, 14.0, 5.5]
    r3_series = np.array([osc_pat[(t // 15) % len(osc_pat)] for t in range(Config.N_TIME)], dtype=float)
    dyn_scens = {
        "a_day1_validation_burst": (dyn_data["traces"]["a_day1_validation_burst"], False),
        "s_day1_validation_burst": (dyn_data["traces"]["s_day1_validation_burst"], False),
        "R1_StepDrop": (r1_series, True),
        "R3_AdversarialOsc": (r3_series, True),
    }
    dyn_pols = [
        "Nominal_QECO_Fixed", "EDF_Crossover", "Greedy_Oracle", "Greedy_EWMA",
        "Stress_QECO_Aligned_Oracle", "CMDP_DRL_Oracle", "Lyapunov_DPP_Oracle", "Binary_SafeRL_Oracle",
        "Q_Shield_ZeroRetrain_Oracle", "Q_Shield_CoTrained_Oracle",
        "Q_Shield_ZeroRetrain_EWMA", "Q_Shield_CoTrained_EWMA",
    ]
    dtasks = [(si, sd, sc, tr, is_ep, pol, ep_count, cpath) for sc, (tr, is_ep) in dyn_scens.items() for pol in dyn_pols for si, sd in enumerate(seeds10)]
    print(f"[3/6 Dynamic FRESH_AUX_10] {len(dtasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        drecs = list(pool.map(_eval_dyn_fresh_worker, dtasks))
    dyn_sum = {}
    for sc in dyn_scens:
        dyn_sum[sc] = {}
        for pol in dyn_pols:
            sub = sorted([r for r in drecs if r["scenario"] == sc and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
            dyn_sum[sc][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics_full}
            if sub[0]["capacity_mae"] is not None:
                dyn_sum[sc][pol]["capacity_mae"] = seed_stats_v3([r["capacity_mae"] for r in sub])
            if "step_track_est" in sub[0]:
                est_m = np.array([r["step_track_est"] for r in sub], dtype=float)
                inn_m = np.array([r["step_track_inn"] for r in sub], dtype=float)
                dyn_sum[sc][pol]["r1_trajectory"] = {
                    "true": sub[0]["step_track_true"],
                    "est_mean": np.mean(est_m, axis=0).tolist(),
                    "est_sd": np.std(est_m, axis=0, ddof=1).tolist() if len(sub) > 1 else np.zeros_like(est_m[0]).tolist(),
                    "inn_mean": np.mean(inn_m, axis=0).tolist(),
                }

    # 4. PHY/MAC + Benign + Beacon-Drop on FRESH_AUX_10
    m_series = _build_phy_dynamic_m_series()
    phy_tiers = ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]
    phy_pols = [
        "Nominal_QECO_Fixed_EWMA", "Greedy_Rule_EWMA", "Stress_QECO_Aligned_EWMA",
        "CMDP_DRL_EWMA", "Lyapunov_DPP_EWMA", "Binary_SafeRL_EWMA",
        "Q_Shield_NoQ_Aligned_EWMA", "Q_Shield_ZeroRetrain_EWMA", "Q_Shield_CoTrained_EWMA",
        "Q_Shield_CoTrained_OraclePHY", "Q_Shield_NoQ_Aligned_RawCSI", "Greedy_Rule_RawCSI",
    ]
    phytasks = [(si, sd, tr, m_series, pol, 0.0, ep_count, cpath) for tr in phy_tiers for pol in phy_pols for si, sd in enumerate(seeds10)]
    benign_pols = ["Nominal_QECO_Fixed_EWMA", "Greedy_Rule_EWMA", "Binary_SafeRL_EWMA", "Q_Shield_CoTrained_EWMA"]
    phytasks.extend([(si, sd, "PHY_Benign", m_series, pol, 0.0, ep_count, cpath) for pol in benign_pols for si, sd in enumerate(seeds10)])
    drop_probs = [0.0, 0.1, 0.3, 0.5, 1.0]
    drop_pols = ["Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "Greedy_Rule_EWMA", "Stress_QECO_Aligned_EWMA"]
    phytasks.extend([(si, sd, "PHY_Dynamic_Burst", m_series, pol, dp, ep_count, cpath) for dp in drop_probs for pol in drop_pols for si, sd in enumerate(seeds10)])
    print(f"[4/6 PHY/MAC + Benign + BeaconDrop FRESH_AUX_10] {len(phytasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        phyrecs = list(pool.map(_eval_phy_fresh_worker, phytasks))
    phy_sum = {}
    for tr in phy_tiers:
        phy_sum[tr] = {}
        for pol in phy_pols:
            seen_s = {}
            for r in phyrecs:
                if r["tier"] == tr and r["policy"] == pol and abs(r["drop_prob"]) < 1e-9:
                    seen_s[r["seed"]] = r
            sub = [seen_s[sd] for sd in seeds10]
            phy_sum[tr][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics_full + ["arq_drops_per_ep"]}
    phy_sum["PHY_Benign"] = {}
    for pol in benign_pols:
        sub = sorted([r for r in phyrecs if r["tier"] == "PHY_Benign" and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
        phy_sum["PHY_Benign"][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics_full + ["arq_drops_per_ep"]}
    beacon_sum = {}
    for pol in drop_pols:
        beacon_sum[pol] = []
        for dp in drop_probs:
            sub = sorted([r for r in phyrecs if r["tier"] == "PHY_Dynamic_Burst" and r["policy"] == pol and abs(r["drop_prob"] - dp) < 1e-9], key=lambda x: seeds10.index(x["seed"]))
            beacon_sum[pol].append({"beacon_drop_prob": dp, **{m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction")}})

    # 5. Mismatch (Parametric + Structural + Stale) on FRESH_AUX_10
    mm_modes = [
        ("param_nominal", ["Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Binary_SafeRL", "Greedy_Rule"]),
        ("param_edge_cap_0.5x", ["Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Binary_SafeRL", "Greedy_Rule"]),
        ("param_conc_plus4", ["Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Binary_SafeRL", "Greedy_Rule"]),
        ("stale_3slots_audit", ["Greedy_Rule", "Binary_SafeRL", "Q_Shield_NoQ_Aligned", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained"]),
        ("struct_density_jitter_30", ["Greedy_Rule", "Binary_SafeRL", "Q_Shield_NoQ_Aligned", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained"]),
        ("struct_nonfifo_sjf_edge_jitter", ["Greedy_Rule", "Binary_SafeRL", "Q_Shield_NoQ_Aligned", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained"]),
    ]
    mmtasks = [(si, sd, st, STRESS_CAPS[st], md, pol, ep_count, cpath) for md, pols in mm_modes for st in ("Medium", "High") for pol in pols for si, sd in enumerate(seeds10)]
    print(f"[5/6 Mismatch FRESH_AUX_10] {len(mmtasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        mmrecs = list(pool.map(_eval_mismatch_fresh_worker, mmtasks))
    mm_sum = {}
    for md, pols in mm_modes:
        mm_sum[md] = {}
        for st in ("Medium", "High"):
            mm_sum[md][st] = {}
            for pol in pols:
                sub = sorted([r for r in mmrecs if r["mode"] == md and r["stress"] == st and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
                mm_sum[md][st][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "ue_energy_per_arrived_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction", "local_action_fraction")}

    # 6. Power, Scalability/Workload, & Alpha Sweep on FRESH_AUX_10
    med_cap = STRESS_CAPS["Medium"]
    pwr_profs = [("LowTX_EdgeFriendly", 2.5, 1.2), ("HighTX_PowerAmp", 1.5, 3.5)]
    pwr_pols = ["Always_Local", "Greedy_Rule", "Stress_QECO_Aligned", "Binary_SafeRL", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained"]
    pwtasks = [(si, sd, pn, pl, pt, med_cap, pol, ep_count, cpath) for pn, pl, pt in pwr_profs for pol in pwr_pols for si, sd in enumerate(seeds10)]
    sc_cfgs = [
        ("scale", "UE20_E2", 20, 2, 0.30, 10), ("scale", "UE40_E4", 40, 4, 0.30, 10),
        ("scale", "UE60_E6", 60, 6, 0.30, 10), ("scale", "UE40_E2", 40, 2, 0.30, 10),
        ("arrival", "p_0.20", 20, 2, 0.20, 10), ("arrival", "p_0.45", 20, 2, 0.45, 10),
        ("deadline", "Dmax_8", 20, 2, 0.30, 8), ("deadline", "Dmax_14", 20, 2, 0.30, 14),
    ]
    sc_pols = ["Greedy_Rule", "Lyapunov_DPP", "Stress_QECO_Aligned", "Binary_SafeRL", "Q_Shield_NoQ", "Q_Shield_CoTrained"]
    sctasks = [(grp, lbl, nu, ne, pr, dm, med_cap, pol, si, sd, ep_count) for grp, lbl, nu, ne, pr, dm in sc_cfgs for pol in sc_pols for si, sd in enumerate(seeds10)]

    # Alpha sweep on a_day1 burst
    import pandas as pd
    df = pd.read_csv(ROOT / "network_stress_profiles" / "abnormal_window_assignments.csv")
    a_m = df[(df["frozen_split"] == "validation") & (df["source_dataset"] == "a_day1")]["offered_load_multiplier"].to_numpy(dtype=float)
    a_pols = ["Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "Binary_SafeRL_EWMA", "Greedy_Rule_EWMA", "Stress_Aligned_EWMA"]
    atasks = []
    for av in (1.0 / 3.0, 0.50, 2.0 / 3.0, 1.00):
        c_ser = np.repeat(Config.UE_TRAN_CAP * np.maximum(a_m ** (-av), 0.25), 20)
        for pol in a_pols:
            for si, sd in enumerate(seeds10):
                atasks.append((si, sd, av, c_ser, pol, ep_count, cpath))

    print(f"[6/6 Power/Scale/Alpha FRESH_AUX_10] {len(pwtasks)}+{len(sctasks)}+{len(atasks)} tasks...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pwrecs = list(pool.map(_eval_power_fresh_worker, pwtasks))
        screcs = list(pool.map(_eval_scale_fresh_worker, sctasks))
        arecs = list(pool.map(_eval_alpha_fresh_worker, atasks))

    pwr_sum = {pn: {pol: {m: seed_stats_v3([r[m] for r in sorted([x for x in pwrecs if x["profile"] == pn and x["policy"] == pol], key=lambda y: seeds10.index(y["seed"]))]) for m in metrics_full[:5]} for pol in pwr_pols} for pn, _, _ in pwr_profs}
    sc_sum = {}
    for grp, lbl, nu, ne, pr, dm in sc_cfgs:
        sc_sum.setdefault(grp, {})[lbl] = {"n_ue": nu, "n_edge": ne, "arrive_prob": pr, "d_max": dm, "Medium": {}}
        for pol in sc_pols:
            sub = sorted([r for r in screcs if r["group"] == grp and r["config"] == lbl and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
            sc_sum[grp][lbl]["Medium"][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics_full[:5]}
    al_sum = {}
    for av in (1.0 / 3.0, 0.50, 2.0 / 3.0, 1.00):
        ak = f"{av:.3f}"
        al_sum[ak] = {}
        for pol in a_pols:
            sub = sorted([r for r in arecs if abs(r["alpha"] - round(av, 3)) < 1e-6 and r["policy"] == pol], key=lambda x: seeds10.index(x["seed"]))
            al_sum[ak][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics_full[:5]}

    aux_out = {
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "n_seeds": len(seeds10),
        "seeds": seeds10,
        "episodes_per_seed": ep_count,
        "trained_checkpoints_note": "Cycles across the 10 independently trained DRL checkpoints via seed_idx % 10 on unseen workload seeds {40001..40910}.",
        "dynamic_summary": dyn_sum,
        "phy_mac_summary": phy_sum,
        "beacon_drop_sweep": beacon_sum,
        "mismatch_summary": mm_sum,
        "power_summary": pwr_sum,
        "scale_workload_summary": sc_sum,
        "alpha_sweep_summary": al_sum,
    }
    if not args.smoke:
        (OUT_DIR / "auxiliary_fresh10_v5.json").write_text(json.dumps(aux_out, indent=2), encoding="utf-8")
    print(f"=== ALL FRESH V5.1 RUNS COMPLETE in {round(time.perf_counter() - t_all, 2)}s ===")


if __name__ == "__main__":
    main()
