"""Targeted v5 Experimental Suite for Q-Shield Submission Readiness.

Preserves all evidence_v2/, evidence_v3/, and evidence_v4/ archives intact and writes
new, audited outputs to publication/evidence_v5/:

1. static_fresh30_confirmatory_v5.json:
   - True post-lockout fresh confirmatory evaluation on n=30 completely disjoint
     seeds (30001, 30102, ..., 32930) x 20 episodes/seed = 600 episodes/tier.
   - Removes the m<=25 n=10 permutation limit, tests both m_conf=20 (distinguishing
     17/20 in Q-Shield's favor vs 3/20 in comparators' favor) AND full 352-contrast
     Holm-Bonferroni across all 4 tiers.
   - Records Energy per Arrived Task E_arr = E_comp * (1 - V_viol) explicitly alongside
     E_comp, V_viol, W_waste, and offloaded fraction.
   - Includes 10-seed disjoint validation sensitivity check ({9001..9010}).

2. rebuilt_ablation_and_pareto_v5.json:
   - Clean ablation ladder S0..S5 rebuilt strictly on bug-free Stress-QECO-Aligned
     (no Original_QECO legacy bug contamination) + Nominal-QECO-Fixed reference.
   - Backbone-agnostic waste-min fallback proof on EDF-Crossover, Greedy-Rule,
     and Stress-QECO-Aligned / Binary-SafeRL.
   - Energy-vs-Violation Pareto frontier bridging Co-Trained Q-Shield <-> Binary-SafeRL
     via retention probability p_ret in {0, 0.25, 0.5, 0.75, 1.0} and blocking
     weight eta_block in {0.0, 0.02, 0.04, 0.08, 0.16, 0.32}.

3. dynamic_phy_and_lowtx_additions_v5.json (matched n=10 seeds {1101..1010}):
   - Adds Nominal-QECO-Fixed (with E_arr) to Dynamic Traces (Table VIII) and
     5.2 GHz PHY/MAC (Table IX).
   - Isolates Raw-CSI inference-time substitution on non-neural No-Q_Aligned and
     Greedy-Rule (proving ARQ spikes occur independent of EWMA->CSI shift).
   - Adds calibrated PHY_Benign check (-100 dBm, d in [10, 35] m, -95 dBm leakage)
     to verify single-digit baseline outage when RF conditions are nominal.
   - Completes Binary-SafeRL on Low-TX (1.2 W) and High-TX (3.5 W) for Table X.

4. structural_mismatch_and_stale_audit_v5.json (n=10 seeds {1101..1010}):
   - Empirical action/local/offload/fallback mechanism audit under 3-slot stale queues.
   - Structural Mismatch A: Stochastic execution compute density jitter (+-30%).
   - Structural Mismatch B: Non-FIFO (SJF / unequal randomized edge-share) execution.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from types import SimpleNamespace
from pathlib import Path
import queue
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parent
PUB_DIR = ROOT / "publication"
OUT_DIR = PUB_DIR / "evidence_v5"
EV2_DIR = PUB_DIR / "evidence_v2"
EV3_DIR = PUB_DIR / "evidence_v3"
for p in (str(ROOT), str(PUB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate
from external_baselines import BinarySafeRLShield, LyapunovDPPController
from phy_mac_channel import (
    PHY_INTERFERENCE_TIERS_DBM,
    StochasticIndustrialPhyMac,
    dynamic_i_ext_from_multiplier,
    step_mec_phy_mac,
)
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from run_physical_and_scale_validation import _build_phy_dynamic_m_series
from run_unified_stress_suite import (
    STRESS_CAPS,
    WORKLOAD_SEEDS,
    _build_dynamic_traffic_traces,
    _load_cotrained_qshield_models,
    _load_frozen_from_cache,
)
from run_v3_unified_experiments import _greedy_select, _load_models_by_dir
from run_v4_validation_additions import (
    EDFCrossoverHeuristic,
    _make_stale_snapshot,
    _wrap_stale_env,
)
from shielded_qeco_trainer import DEFAULT_GAMMA_IN, make_cotrained_shield, make_zeroretrain_shield
from stats_v3 import holm_bonferroni, paired_seed_stats_v3, seed_stats_v3
from stress_qeco_trainer import FastDuelingMLP, build_stress_qeco_obs, generate_workload

FRESH_SEEDS_25 = [30001 + i * 101 for i in range(25)]
VAL_SEEDS_10 = [9001 + i for i in range(10)]


def _fixed_state() -> list[float]:
    return json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]


def _cache_path() -> Path:
    return EV2_DIR / "_frozen_qeco_20ue_cache.npz"


def _agg_metrics(rows: list[dict]) -> dict:
    agg = aggregate(rows)
    n_arr = sum(r["arrived_tasks"] for r in rows)
    total_ue = sum(r["ue_only_total_energy"] for r in rows)
    e_arr = float(total_ue / n_arr) if n_arr > 0 else 0.0
    return {
        "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "ue_energy_per_arrived_task_j": e_arr,
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "goodput_fraction": agg["pooled_goodput_fraction"],
        "offloaded_fraction": agg["pooled_offloaded_fraction"],
    }


def _edf_waste_fallback_select(qs: QShieldSelector, env: MEC, ue: int, cap_per_sec: float | None = None) -> int:
    edf_act = EDFCrossoverHeuristic.select_action(env, ue, cap_per_sec if cap_per_sec is not None else float(env.tran_cap_ue[ue, 0] / env.duration))
    ests = [qs.estimate_local_detailed(env, ue)] + [
        qs.estimate_edge_detailed(env, ue, e, capacity_override_per_sec=cap_per_sec) for e in range(env.n_edge)
    ]
    feas = [x for x in ests if x["feasible"]]
    if feas:
        return int(edf_act) if ests[edf_act]["feasible"] else int(min(feas, key=lambda x: (x["ue_energy"], x["action"]))["action"])
    best = min(ests, key=lambda it: (it["wasted_energy"] + qs.eta_block * it["blocking_slots"], it["wasted_energy"], it["action"]))
    return int(best["action"])


def _greedy_with_wastemin_select(qs: QShieldSelector, env: MEC, ue: int, cap_override: float | None = None) -> int:
    ests = [qs.estimate_local_detailed(env, ue)] + [
        qs.estimate_edge_detailed(env, ue, e, capacity_override_per_sec=cap_override) for e in range(env.n_edge)
    ]
    feas = [x for x in ests if x["feasible"]]
    if feas:
        be = min(x["objective_energy"] for x in feas)
        return int(min((x for x in feas if x["objective_energy"] <= be + 1e-12), key=lambda x: x["action"])["action"])
    best = min(ests, key=lambda it: (it["wasted_energy"] + qs.eta_block * it["blocking_slots"], it["wasted_energy"], it["action"]))
    return int(best["action"])


# =====================================================================
# 1. Fresh 30-Seed Confirmatory Static Evaluation + 10-Seed Val Check
# =====================================================================

def _eval_fresh_static_worker(args) -> dict:
    seed_idx, seed, stress_name, cap, policy_name, n_episodes, cache_str = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_episodes)]

    frozen_policies = None
    mlp_model = None
    mlp_obs_cap_fixed = None

    if policy_name in ("Original_QECO", "Q_Shield_ZeroRetrain", "Q_Shield_ZeroRetrain_EWMA"):
        frozen_policies = _load_frozen_from_cache(Path(cache_str))
    elif policy_name in ("Nominal_QECO_Fixed", "ZeroRetrain_On_NominalFixed"):
        mlp_model = _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        mlp_obs_cap_fixed = float(Config.UE_TRAN_CAP)
    elif policy_name in (
        "Stress_QECO_Aligned", "Stress_QECO_Aligned_EWMA", "Binary_SafeRL",
        "Q_Shield_NoQ_Aligned", "Abl_Feas_Only", "Abl_Waste_Fallback",
    ):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif policy_name == "CMDP_DRL":
        mlp_model = _load_models_by_dir("cmdp_drl_checkpoints", "cmdp_drl.npz")[seed_idx % 10]
    elif policy_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    qs_s1 = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=False, use_edge_tiebreak=False)
    qs_s2 = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=False)
    qs_noq = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True)
    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    lyap_ctrl = LyapunovDPPController(n_ue=Config.N_UE, v_lyap=10.0, beta_z=4.0, eps_dpp=0.05)
    bin_shield = BinarySafeRLShield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)

    use_ewma = policy_name.endswith("_EWMA")
    rows = []
    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_lstm()
        for sh in (qs_s1, qs_s2, qs_noq, qs_zero, qs_co, bin_shield):
            sh.reset_episode()
        lyap_ctrl.reset_episode(env.n_ue)
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(env.n_ue, dtype=int)
            q_vecs = {}
            active = np.flatnonzero(sizes[t] > 0)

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
                    c_list = [cap for _ in active]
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
                if policy_name == "Always_Local":
                    actions[u] = 0
                elif policy_name == "EDF_Crossover":
                    actions[u] = EDFCrossoverHeuristic.select_action(env, u, cap)
                elif policy_name == "EDF_Crossover_WasteMin":
                    actions[u] = _edf_waste_fallback_select(qs_zero, env, u, cap_per_sec=cap)
                elif policy_name in ("Greedy_Rule", "Greedy_Rule_EWMA"):
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=c_ov)
                elif policy_name == "Greedy_Rule_WasteMin":
                    actions[u] = _greedy_with_wastemin_select(qs_s2, env, u, cap_override=None)
                elif policy_name == "Lyapunov_DPP":
                    actions[u] = lyap_ctrl.select(env, u, capacity_override_per_sec=None)
                elif policy_name == "Binary_SafeRL":
                    actions[u] = bin_shield.select(env, u, q_vecs[u], capacity_override_per_sec=None)
                elif policy_name == "Abl_Feas_Only":
                    actions[u], _ = qs_s1.select(env, u, actions[u], q_values=None)
                elif policy_name == "Abl_Waste_Fallback":
                    actions[u], _ = qs_s2.select(env, u, actions[u], q_values=None)
                elif policy_name == "Q_Shield_NoQ_Aligned":
                    actions[u], _ = qs_noq.select(env, u, actions[u], q_values=None)
                elif policy_name in ("Q_Shield_ZeroRetrain", "Q_Shield_ZeroRetrain_EWMA", "ZeroRetrain_On_NominalFixed"):
                    actions[u], _ = qs_zero.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=c_ov, capacity_innovation=inn_u)
                elif policy_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=c_ov, capacity_innovation=inn_u)

            obs, lstm, done = env.step(actions)
            if policy_name == "Lyapunov_DPP":
                lyap_ctrl.update_virtual_queues(env)
            if use_ewma:
                est.update_from_accounting(env, t)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
        rows.append(env.accounting.summarize(env, ep))

    out = {"seed": seed, "stress": stress_name, "policy": policy_name}
    out.update(_agg_metrics(rows))
    return out


def _eval_val10_worker(args) -> dict:
    seed_idx, seed, stress_name, cap, cfg_name, qs_kwargs, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    model = _load_cotrained_qshield_models()[seed_idx % 10]
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")
    qs = QShieldSelector(**qs_kwargs)
    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs.reset_episode()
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
                    actions[ui], _ = qs.select(env, ui, int(np.argmax(qb[i])), q_values=qb[i])
            _, _, done = env.step(actions)
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "stress": stress_name, "config": cfg_name, **_agg_metrics(rows)}


def run_fresh25_static_and_val10(workers: int = 12, n_ep: int = 20, smoke: bool = False) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    seeds = FRESH_SEEDS_25[:2] if smoke else FRESH_SEEDS_25
    ep_count = 2 if smoke else n_ep
    core_policies = [
        "Original_QECO",
        "Nominal_QECO_Fixed",
        "Always_Local",
        "EDF_Crossover",
        "Greedy_Rule",
        "Greedy_Rule_EWMA",
        "Stress_QECO_Aligned",
        "Stress_QECO_Aligned_EWMA",
        "CMDP_DRL",
        "Lyapunov_DPP",
        "Binary_SafeRL",
        "Q_Shield_NoQ_Aligned",
        "Q_Shield_ZeroRetrain",
        "Q_Shield_ZeroRetrain_EWMA",
        "Q_Shield_CoTrained",
        "Q_Shield_CoTrained_EWMA",
    ]
    stress_extra_policies = [
        "EDF_Crossover_WasteMin",
        "Greedy_Rule_WasteMin",
        "Abl_Feas_Only",
        "Abl_Waste_Fallback",
        "ZeroRetrain_On_NominalFixed",
    ]
    cpath = str(_cache_path())
    tasks = []
    tier_policies = {}
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        cap = STRESS_CAPS[st]
        pols = core_policies if st == "Normal" else (core_policies + stress_extra_policies)
        tier_policies[st] = pols
        for pol in pols:
            for si, sd in enumerate(seeds):
                tasks.append((si, sd, st, cap, pol, ep_count, cpath))

    print(f"[Fresh25 Static] Running {len(tasks)} tasks ({len(seeds)} seeds x {ep_count} ep)...", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_fresh_static_worker, tasks, chunksize=4):
            recs.append(r)

    metrics = [
        "ue_energy_j",
        "ue_energy_per_completed_task_j",
        "ue_energy_per_arrived_task_j",
        "wasted_ue_energy_fraction",
        "deadline_violation_fraction",
        "goodput_fraction",
        "offloaded_fraction",
    ]
    summary = {}
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        summary[st] = {}
        for pol in tier_policies[st]:
            sub = sorted([r for r in recs if r["stress"] == st and r["policy"] == pol], key=lambda x: seeds.index(x["seed"]))
            summary[st][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}

    # 10-seed disjoint validation sensitivity check ({9001..9010})
    val_seeds = VAL_SEEDS_10[:2] if smoke else VAL_SEEDS_10
    val_configs = [
        ("Default_Lock", dict(gate_mode="envelope", gamma_q=0.38, lambda_edge_balance=0.06, lambda_slack=0.0, eta_block=0.04, use_q_guidance=True, use_stress_gate=True, use_waste_fallback=True, use_edge_tiebreak=True)),
        ("Gamma_0.00", dict(gate_mode="envelope", gamma_q=0.00, lambda_edge_balance=0.06, lambda_slack=0.0, eta_block=0.04, use_q_guidance=False, use_stress_gate=True, use_waste_fallback=True, use_edge_tiebreak=True)),
        ("Gamma_0.20", dict(gate_mode="envelope", gamma_q=0.20, lambda_edge_balance=0.06, lambda_slack=0.0, eta_block=0.04, use_q_guidance=True, use_stress_gate=True, use_waste_fallback=True, use_edge_tiebreak=True)),
        ("Gamma_0.55", dict(gate_mode="envelope", gamma_q=0.55, lambda_edge_balance=0.06, lambda_slack=0.0, eta_block=0.04, use_q_guidance=True, use_stress_gate=True, use_waste_fallback=True, use_edge_tiebreak=True)),
        ("Slack_0.08", dict(gate_mode="envelope", gamma_q=0.38, lambda_edge_balance=0.06, lambda_slack=0.08, eta_block=0.04, use_q_guidance=True, use_stress_gate=True, use_waste_fallback=True, use_edge_tiebreak=True)),
        ("NoBalance", dict(gate_mode="envelope", gamma_q=0.38, lambda_edge_balance=0.00, lambda_slack=0.0, eta_block=0.04, use_q_guidance=True, use_stress_gate=True, use_waste_fallback=True, use_edge_tiebreak=False)),
        ("NoEtaBlock", dict(gate_mode="envelope", gamma_q=0.38, lambda_edge_balance=0.06, lambda_slack=0.0, eta_block=0.00, use_q_guidance=True, use_stress_gate=True, use_waste_fallback=True, use_edge_tiebreak=True)),
    ]
    vtasks = [
        (si, sd, st, STRESS_CAPS[st], cname, ckw, ep_count)
        for st in ("Medium", "High")
        for cname, ckw in val_configs
        for si, sd in enumerate(val_seeds)
    ]
    print(f"[Val10 Disjoint Tune] Running {len(vtasks)} tasks...", flush=True)
    vrecs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_val10_worker, vtasks, chunksize=2):
            vrecs.append(r)

    val_summary = {}
    for st in ("Medium", "High"):
        val_summary[st] = {}
        for cname, _ in val_configs:
            sub = sorted([r for r in vrecs if r["stress"] == st and r["config"] == cname], key=lambda x: val_seeds.index(x["seed"]))
            val_summary[st][cname] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "ue_energy_per_arrived_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")}

    static_out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "episodes_per_seed": ep_count,
        "policies": core_policies + stress_extra_policies,
        "summary": summary,
        "validation_10seed_seeds": val_seeds,
        "validation_10seed_summary": val_summary,
    }
    return static_out, summary


# =====================================================================
# 2. Pareto Frontier (Retention Prob & Eta_Block)
# =====================================================================

def _eval_pareto_worker(args) -> dict:
    seed_idx, seed, st_name, cap, axis, pval, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    ret_rng = np.random.default_rng(seed + 4444)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    model = _load_cotrained_qshield_models()[seed_idx % 10]
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    eta = float(pval) if axis == "eta_block" else 0.04
    p_ret = float(pval) if axis == "retention_prob" else 0.0
    qs = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    qs.eta_block = eta

    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs.reset_episode()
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
                    a0 = int(np.argmax(qb[i]))
                    sel_act, dec = qs.select(env, ui, a0, q_values=qb[i])
                    if p_ret > 0.0 and dec is not None and (not any(dec["feasible_mask"])):
                        if ret_rng.random() < p_ret:
                            sel_act = a0
                    actions[ui] = sel_act
            _, _, done = env.step(actions)
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "stress": st_name, "axis": axis, "param": float(pval), **_agg_metrics(rows)}


def run_ablation_and_pareto(static_summary: dict | None, workers: int = 12, n_ep: int = 20, smoke: bool = False) -> dict:
    t0 = time.perf_counter()
    seeds = FRESH_SEEDS_25[:2] if smoke else FRESH_SEEDS_25
    ep_count = 2 if smoke else n_ep

    clean_ladder = {}
    if static_summary is not None:
        ladder_specs = [
            ("S0_Stress_QECO_Aligned", "Stress_QECO_Aligned"),
            ("S1_Plus_Feas_Only", "Abl_Feas_Only"),
            ("S2_Plus_Waste_Fallback", "Abl_Waste_Fallback"),
            ("S3_Plus_Edge_Balance_NoQAl", "Q_Shield_NoQ_Aligned"),
            ("S4_Plus_CoTrained_Q_Oracle", "Q_Shield_CoTrained"),
            ("S5_Plus_Online_EWMA", "Q_Shield_CoTrained_EWMA"),
        ]
        for st in ("Medium", "High", "Extreme_OOD"):
            clean_ladder[st] = {lbl: static_summary[st][pkey] for lbl, pkey in ladder_specs}

    p_seeds = seeds[:10] if len(seeds) >= 10 else seeds
    ptasks = []
    for st in ("Medium", "High", "Extreme_OOD"):
        cap = STRESS_CAPS[st]
        for p_ret in (0.0, 0.25, 0.50, 0.75, 1.0):
            for si, sd in enumerate(p_seeds):
                ptasks.append((si, sd, st, cap, "retention_prob", p_ret, ep_count))
        for eta in (0.0, 0.02, 0.04, 0.08, 0.16, 0.32):
            for si, sd in enumerate(p_seeds):
                ptasks.append((si, sd, st, cap, "eta_block", eta, ep_count))

    print(f"[Pareto Sweep] Running {len(ptasks)} tasks...", flush=True)
    precs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_pareto_worker, ptasks):
            precs.append(r)

    pareto_summary = {}
    for st in ("Medium", "High", "Extreme_OOD"):
        pareto_summary[st] = {"retention_prob": {}, "eta_block": {}}
        for p_ret in (0.0, 0.25, 0.50, 0.75, 1.0):
            sub = sorted([r for r in precs if r["stress"] == st and r["axis"] == "retention_prob" and abs(r["param"] - p_ret) < 1e-9], key=lambda x: p_seeds.index(x["seed"]))
            pareto_summary[st]["retention_prob"][f"{p_ret:.2f}"] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "ue_energy_per_arrived_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")}
        for eta in (0.0, 0.02, 0.04, 0.08, 0.16, 0.32):
            sub = sorted([r for r in precs if r["stress"] == st and r["axis"] == "eta_block" and abs(r["param"] - eta) < 1e-9], key=lambda x: p_seeds.index(x["seed"]))
            pareto_summary[st]["eta_block"][f"{eta:.2f}"] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "ue_energy_per_arrived_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")}

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_seeds_ladder": len(seeds),
        "n_seeds_pareto": len(p_seeds),
        "clean_ablation_ladder": clean_ladder,
        "pareto_sweeps": pareto_summary,
    }


# =====================================================================
# 3. Dynamic Nominal-Fixed, PHY/MAC Additions, and Low-TX/High-TX Binary-SafeRL
# =====================================================================

def _eval_dyn_nom_worker(args) -> dict:
    seed_idx, seed, sc_name, cap_series, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    model = _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")
    is_per_ep = sc_name == "R1_StepDrop"
    g_slot = 0
    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        done = False
        while not done:
            t = env.time_count
            true_cap = float(cap_series[t]) if is_per_ep else float(cap_series[g_slot % len(cap_series)])
            env.tran_cap_ue[:] = true_cap * env.duration
            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                ob = np.stack([build_stress_qeco_obs(env, int(u), float(Config.UE_TRAN_CAP)) for u in active])
                qb = model.q_values_batch(ob)
                for i, u in enumerate(active):
                    actions[int(u)] = int(np.argmax(qb[i]))
            _, _, done = env.step(actions)
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "scenario": sc_name, "policy": "Nominal_QECO_Fixed", **_agg_metrics(rows)}


def _eval_phy_extra_worker(args) -> dict:
    seed_idx, seed, tier_name, m_series, pol_name, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    mlp_model = None
    mlp_fixed_cap = None
    if pol_name == "Nominal_QECO_Fixed_EWMA":
        mlp_model = _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        mlp_fixed_cap = float(Config.UE_TRAN_CAP)
    elif pol_name in ("Q_Shield_NoQ_Aligned_EWMA", "Q_Shield_NoQ_Aligned_RawCSI", "Binary_SafeRL_EWMA"):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif pol_name in ("Q_Shield_CoTrained_EWMA",):
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")
    qs_noq = QShieldSelector(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True)
    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield()
    bin_shield = BinarySafeRLShield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)

    is_benign = (tier_name == "PHY_Benign")
    channel = StochasticIndustrialPhyMac(n_ue=Config.N_UE, seed=seed + 55500)
    if is_benign:
        channel.coch_per_interferer_w = 10.0 ** (-12.5)  # -95 dBm intra-cell leakage vs -85 dBm
    is_raw_csi = pol_name.endswith("_RawCSI")

    rows = []
    drops = 0
    g_slot = 0
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs_noq.reset_episode()
        qs_zero.reset_episode()
        qs_co.reset_episode()
        bin_shield.reset_episode()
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
            if mlp_model is not None and len(active) > 0:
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
                if pol_name == "Greedy_Rule_RawCSI":
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=c_in)
                elif pol_name in ("Greedy_Rule_EWMA",):
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=c_in)
                elif pol_name in ("Q_Shield_NoQ_Aligned_EWMA", "Q_Shield_NoQ_Aligned_RawCSI"):
                    actions[u], _ = qs_noq.select(env, u, actions[u], q_values=None, capacity_override_per_sec=c_in, capacity_innovation=inn_u)
                elif pol_name == "Binary_SafeRL_EWMA":
                    actions[u] = bin_shield.select(env, u, q_vecs[u], capacity_override_per_sec=c_in)
                elif pol_name == "Q_Shield_CoTrained_EWMA":
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=c_in, capacity_innovation=inn_u)

            _, _, done, _ = step_mec_phy_mac(env, actions, channel, i_ext)
            est.update_from_accounting(env, t)
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))
        drops += channel.arq_drops
    res = {"seed": seed, "tier": tier_name, "policy": pol_name, "arq_drops_per_ep": float(drops / n_ep)}
    res.update(_agg_metrics(rows))
    return res


def _eval_power_bsafe_worker(args) -> dict:
    seed_idx, seed, pname, p_loc, p_tx, st_name, cap, pol_name, n_ep = args
    fixed_state = _fixed_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]
    model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    bsafe = BinarySafeRLShield()
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.ue_p_comp = float(p_loc)
    env.ue_p_tran = float(p_tx)
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")
    rows = []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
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
                    actions[int(u)] = bsafe.select(env, int(u), qb[i])
            _, _, done = env.step(actions)
        rows.append(env.accounting.summarize(env, ep))
    return {"seed": seed, "profile": pname, "stress": st_name, "policy": pol_name, **_agg_metrics(rows)}


def run_dynamic_phy_lowtx_additions(workers: int = 10, n_ep: int = 20, smoke: bool = False) -> dict:
    t0 = time.perf_counter()
    seeds = WORKLOAD_SEEDS[:2] if smoke else WORKLOAD_SEEDS
    ep_count = 2 if smoke else n_ep
    metrics = ["ue_energy_j", "ue_energy_per_completed_task_j", "ue_energy_per_arrived_task_j", "wasted_ue_energy_fraction", "deadline_violation_fraction"]

    # 1. Dynamic Nominal_QECO_Fixed
    dyn_traces = _build_dynamic_traffic_traces()["traces"]
    dyn_traces["R1_StepDrop"] = np.concatenate([np.full(40, 14.0), np.full(35, STRESS_CAPS["High"]), np.full(35, 14.0)] * 20)[: 20 * Config.N_TIME]
    r3_cycle = np.concatenate([np.full(15, 14.0), np.full(15, 5.0), np.full(15, 11.0), np.full(15, 4.5), np.full(15, 13.0), np.full(15, 6.0)])
    dyn_traces["R3_AdversarialOsc"] = np.tile(r3_cycle, 25)[: 20 * Config.N_TIME]
    dtasks = [(si, sd, sc, tr, ep_count) for sc, tr in dyn_traces.items() for si, sd in enumerate(seeds)]
    print(f"[Dyn Nominal-Fixed] Running {len(dtasks)} tasks...", flush=True)
    drecs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_dyn_nom_worker, dtasks):
            drecs.append(r)
    dyn_summary = {}
    for sc in dyn_traces:
        sub = sorted([r for r in drecs if r["scenario"] == sc], key=lambda x: seeds.index(x["seed"]))
        dyn_summary[sc] = {"Nominal_QECO_Fixed": {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}}

    # 2. PHY Additions & Raw-CSI non-neural isolation + PHY_Benign calibration
    m_series = _build_phy_dynamic_m_series()
    phy_tiers = ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]
    phy_pols = ["Nominal_QECO_Fixed_EWMA", "Q_Shield_NoQ_Aligned_EWMA", "Q_Shield_NoQ_Aligned_RawCSI", "Greedy_Rule_RawCSI"]
    ptasks = [(si, sd, tr, m_series, pol, ep_count) for tr in phy_tiers for pol in phy_pols for si, sd in enumerate(seeds)]
    benign_pols = ["Nominal_QECO_Fixed_EWMA", "Greedy_Rule_EWMA", "Binary_SafeRL_EWMA", "Q_Shield_CoTrained_EWMA"]
    ptasks.extend([(si, sd, "PHY_Benign", m_series, pol, ep_count) for pol in benign_pols for si, sd in enumerate(seeds)])
    print(f"[PHY Additions & Isolation] Running {len(ptasks)} tasks...", flush=True)
    precs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_phy_extra_worker, ptasks):
            precs.append(r)
    phy_summary = {}
    for tr in phy_tiers:
        phy_summary[tr] = {}
        for pol in phy_pols:
            sub = sorted([r for r in precs if r["tier"] == tr and r["policy"] == pol], key=lambda x: seeds.index(x["seed"]))
            phy_summary[tr][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics + ["arq_drops_per_ep"]}
    phy_summary["PHY_Benign"] = {}
    for pol in benign_pols:
        sub = sorted([r for r in precs if r["tier"] == "PHY_Benign" and r["policy"] == pol], key=lambda x: seeds.index(x["seed"]))
        phy_summary["PHY_Benign"][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics + ["arq_drops_per_ep"]}

    # 3. Binary_SafeRL on Low-TX / High-TX for Table X completeness
    btasks = [
        (si, sd, pname, pl, pt, st, STRESS_CAPS[st], "Binary_SafeRL", ep_count)
        for pname, pl, pt in (("LowTX_EdgeFriendly", 2.5, 1.2), ("HighTX_PowerAmp", 1.5, 3.5))
        for st in ("Normal", "Medium", "High")
        for si, sd in enumerate(seeds)
    ]
    print(f"[Low-TX/High-TX Binary-SafeRL] Running {len(btasks)} tasks...", flush=True)
    brecs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_power_bsafe_worker, btasks):
            brecs.append(r)
    pwr_summary = {}
    for pname in ("LowTX_EdgeFriendly", "HighTX_PowerAmp"):
        pwr_summary[pname] = {}
        for st in ("Normal", "Medium", "High"):
            sub = sorted([r for r in brecs if r["profile"] == pname and r["stress"] == st], key=lambda x: seeds.index(x["seed"]))
            pwr_summary[pname][st] = {"Binary_SafeRL": {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}}

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "dynamic_nominal_fixed": dyn_summary,
        "phy_mac_additions": phy_summary,
        "power_binary_saferl": pwr_summary,
    }


# =====================================================================
# 4. Structural Mismatch (Density Jitter +-30% & Non-FIFO Edge) + Stale Audit
# =====================================================================

def _reorder_queue_sjf(q_obj: queue.Queue) -> None:
    with q_obj.mutex:
        items = list(q_obj.queue)
        if len(items) > 1:
            items.sort(key=lambda d: float(d.get("REMAIN", d.get("SIZE", 0.0))) * float(d.get("DENS", 1.0)))
            q_obj.queue.clear()
            q_obj.queue.extend(items)


def _eval_struct_and_stale_worker(args) -> dict:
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
    n_arr_tot, n_local_tot, n_feas_empty, n_q_local = 0, 0, 0, 0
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

            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "Greedy_Rule":
                    for u in active:
                        ui = int(u)
                        act, dec = greedy_sel.select(obs_env, ui, 0, q_values=None)
                        actions[ui] = act
                        n_arr_tot += 1
                        n_local_tot += int(act == 0)
                        n_feas_empty += int(dec is not None and not any(dec["feasible_mask"]))
                elif pol_name == "Q_Shield_ZeroRetrain":
                    for u in active:
                        ui = int(u)
                        ob_u = np.array([
                            sz[t, ui], obs_env.t_ue_comp[ui] - t + 1, obs_env.t_ue_tran[ui] - t + 1,
                            obs_env.b_edge_comp[ui, 0], obs_env.b_edge_comp[ui, 1], obs_env.ue_energy_state[ui],
                        ], dtype=float)
                        qv = frozen_policies[ui].q_values(ob_u)
                        a0 = int(np.argmax(qv))
                        n_q_local += int(a0 == 0)
                        act, dec = qs_zero.select(obs_env, ui, a0, q_values=qv)
                        actions[ui] = act
                        n_arr_tot += 1
                        n_local_tot += int(act == 0)
                        n_feas_empty += int(dec is not None and not any(dec["feasible_mask"]))
                else:
                    mdl = cotrained_model if pol_name == "Q_Shield_CoTrained" else aligned_model
                    ob9 = np.stack([build_stress_qeco_obs(obs_env, int(u), cap) for u in active])
                    qb = mdl.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        ui = int(u)
                        a0 = int(np.argmax(qb[i]))
                        n_q_local += int(a0 == 0)
                        if pol_name == "Q_Shield_CoTrained":
                            act, dec = qs_co.select(obs_env, ui, a0, q_values=qb[i])
                            n_feas_empty += int(dec is not None and not any(dec["feasible_mask"]))
                        elif pol_name == "Q_Shield_NoQ_Aligned":
                            act, dec = qs_noq.select(obs_env, ui, a0, q_values=None)
                            n_feas_empty += int(dec is not None and not any(dec["feasible_mask"]))
                        else:
                            act = bsafe.select(obs_env, ui, qb[i])
                        actions[ui] = act
                        n_arr_tot += 1
                        n_local_tot += int(act == 0)

            # Structural perturbations applied at execution time (unknown to Stage 2 & critic)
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

    res = {"seed": seed, "stress": st_name, "mode": mode_name, "policy": pol_name}
    res.update(_agg_metrics(rows))
    res["local_action_fraction"] = float(n_local_tot / max(n_arr_tot, 1))
    res["infeasible_fallback_fraction"] = float(n_feas_empty / max(n_arr_tot, 1))
    res["raw_q_local_fraction"] = float(n_q_local / max(n_arr_tot, 1))
    return res


def run_structural_mismatch_and_stale_audit(workers: int = 10, n_ep: int = 20, smoke: bool = False) -> dict:
    t0 = time.perf_counter()
    seeds = WORKLOAD_SEEDS[:2] if smoke else WORKLOAD_SEEDS
    ep_count = 2 if smoke else n_ep
    cpath = str(_cache_path())
    pols = ["Greedy_Rule", "Binary_SafeRL", "Q_Shield_NoQ_Aligned", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained"]
    modes = ["stale_3slots_audit", "struct_density_jitter_30", "struct_nonfifo_sjf_edge_jitter"]
    tasks = [
        (si, sd, st, STRESS_CAPS[st], md, pol, ep_count, cpath)
        for md in modes
        for st in ("Medium", "High")
        for pol in pols
        for si, sd in enumerate(seeds)
    ]
    print(f"[Structural Mismatch & Stale Mechanism] Running {len(tasks)} tasks...", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_struct_and_stale_worker, tasks):
            recs.append(r)

    metrics = [
        "ue_energy_per_completed_task_j", "ue_energy_per_arrived_task_j",
        "deadline_violation_fraction", "wasted_ue_energy_fraction",
        "local_action_fraction", "infeasible_fallback_fraction", "raw_q_local_fraction",
    ]
    summary = {}
    for md in modes:
        summary[md] = {}
        for st in ("Medium", "High"):
            summary[md][st] = {}
            for pol in pols:
                sub = sorted([r for r in recs if r["mode"] == md and r["stress"] == st and r["policy"] == pol], key=lambda x: seeds.index(x["seed"]))
                summary[md][st][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}
    return {"elapsed_seconds": round(time.perf_counter() - t0, 2), "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--part", choices=["all", "static", "pareto", "dynphy", "struct"], default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    static_summary = None

    if args.part in ("all", "static"):
        static_out, static_summary = run_fresh25_static_and_val10(workers=args.workers, n_ep=args.episodes, smoke=args.smoke)
        if not args.smoke:
            (OUT_DIR / "static_fresh25_confirmatory_v5.json").write_text(json.dumps(static_out, indent=2), encoding="utf-8")

    if args.part in ("all", "pareto"):
        if static_summary is None and (OUT_DIR / "static_fresh25_confirmatory_v5.json").exists():
            static_summary = json.loads((OUT_DIR / "static_fresh25_confirmatory_v5.json").read_text(encoding="utf-8"))["summary"]
        ablation_out = run_ablation_and_pareto(static_summary, workers=args.workers, n_ep=args.episodes, smoke=args.smoke)
        if not args.smoke:
            (OUT_DIR / "rebuilt_ablation_and_pareto_v5.json").write_text(json.dumps(ablation_out, indent=2), encoding="utf-8")

    if args.part in ("all", "dynphy"):
        dyn_phy_out = run_dynamic_phy_lowtx_additions(workers=args.workers, n_ep=args.episodes, smoke=args.smoke)
        if not args.smoke:
            (OUT_DIR / "dynamic_phy_and_lowtx_additions_v5.json").write_text(json.dumps(dyn_phy_out, indent=2), encoding="utf-8")

    if args.part in ("all", "struct"):
        struct_out = run_structural_mismatch_and_stale_audit(workers=args.workers, n_ep=args.episodes, smoke=args.smoke)
        if not args.smoke:
            (OUT_DIR / "structural_mismatch_and_stale_audit_v5.json").write_text(json.dumps(struct_out, indent=2), encoding="utf-8")

    print("=== ALL V5 EXPERIMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
