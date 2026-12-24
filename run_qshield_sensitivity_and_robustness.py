"""Q-Shield sensitivity, unified 8-stage ablation ladder, and robustness stress tests.

Generates verified experimental data for the unified Co-Trained + Zero-Retrain Q-Shield suite:
1. 8-Stage Component Ablation Ladder (10 seeds x 20 episodes) across Normal, Medium, High, Extreme_OOD
   with Cohen's d_z, paired Student-t 95% CIs, t-stats, and exact two-sided sign-flip p-values:
   L0 Original QECO -> L1 Feas+Energy -> L2 +Waste Fallback -> L3 +Edge Balance (lambda_slack=0)
   -> L3b +Slack Variant (lambda_slack=0.08) -> L4 Zero-Retrain Q-Shield -> L5 Co-Trained Q-Shield
   -> L6 Co-Trained + Online EWMA + Innovation Gate.
2. Hyperparameter sensitivity sweeps:
   - Frozen Q-guidance gamma_Q (nominal gate ON vs OFF)
   - Co-Trained Q-guidance gamma_in (envelope gate ON vs OFF, incl. Extreme_OOD C=4.5)
   - Deadline-slack shadow price lambda_slack in {0.0, 0.04, 0.08, 0.16, 0.30}
   - Edge load-balance weight lambda_edge_balance in {0.0, 0.03, 0.06, 0.15}
   - EWMA adaptation rates (alpha_down, alpha_up) under a_day1 burst
3. Robustness stress tests:
   - R1: Sudden mid-episode step drop & recovery (14.0 -> 6.33 -> 14.0) with slot-by-slot EWMA trajectory.
   - R2: Multiplicative Gaussian capacity-estimation noise sigma in {0%, 5%, 10%, 20%, 30%}.
   - R3: Unseen adversarial oscillating congestion pattern (14.0 -> 5.0 -> 11.0 -> 4.5 -> 13.0 -> 6.0).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy import stats as sp_stats

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate
from q_shield_selector import QShieldSelector, OnlineCapacityEstimator
from stress_aware_selector import StressAwareSelector
from shielded_qeco_trainer import (
    DEFAULT_GAMMA_IN,
    make_cotrained_shield,
    make_zeroretrain_shield,
)
from run_unified_stress_suite import (
    WORKLOAD_SEEDS,
    STRESS_CAPS,
    _export_frozen_qeco_cache,
    _load_frozen_from_cache,
    _load_stress_qeco_models,
    _load_cotrained_qshield_models,
    _build_dynamic_traffic_traces,
)
from stress_qeco_trainer import build_stress_qeco_obs, generate_workload

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "publication" / "evidence_v2"


def seed_stats_full(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    n = len(a)
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    w = t_crit * se
    return {"n": n, "mean": m, "sd": sd, "se": se, "ci95": [m - w, m + w], "seed_means": a.tolist()}


def paired_with_effect_size(a_vals: list[float], b_vals: list[float]) -> dict:
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    d = a - b
    s = seed_stats_full(d.tolist())
    n = s["n"]
    t_stat = float(s["mean"] / s["se"]) if s["se"] > 1e-15 else None
    cohens_dz = float(s["mean"] / s["sd"]) if s["sd"] > 1e-15 else None
    perms = np.array([abs(np.dot(d, sg)) for sg in itertools.product((-1.0, 1.0), repeat=n)])
    exact_p = float(np.mean(perms >= abs(d.sum()) - 1e-12))
    s.update(t_stat=t_stat, cohens_dz=cohens_dz, exact_signflip_p=exact_p)
    return s


def _run_ablation_worker(args) -> dict:
    seed_idx, seed, stress_name, cap, stage_name, qs_kwargs, backbone, n_ep, cache_str = args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if backbone == "frozen" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if backbone == "cotrained" else None

    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    qs = QShieldSelector(**qs_kwargs) if qs_kwargs is not None else None
    use_ewma = stage_name in ("L6_CoTrained_Online_EWMA",)
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP) if use_ewma else None

    rows = []
    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        if qs is not None:
            qs.reset_episode()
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
            elif cotrained_model is not None and len(active) > 0:
                c_list = [est.get_capacity(int(u)) if est is not None else cap for u in active]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active, c_list)])
                qb = cotrained_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    u_int = int(u)
                    q_vecs[u_int] = qb[i]
                    actions[u_int] = int(np.argmax(qb[i]))

            if qs is not None:
                for u in active:
                    u = int(u)
                    cap_ov = est.get_capacity(u) if est is not None else None
                    inn_u = est.get_innovation(u) if est is not None else 0.0
                    actions[u], _ = qs.select(
                        env, u, actions[u],
                        q_values=q_vecs.get(u),
                        capacity_override_per_sec=cap_ov,
                        capacity_innovation=inn_u,
                    )
            obs, lstm, done = env.step(actions)
            if est is not None:
                est.update_from_accounting(env, t)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
        rows.append(env.accounting.summarize(env, ep))
    agg = aggregate(rows)
    return {
        "seed": seed,
        "stress": stress_name,
        "stage": stage_name,
        "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
        "j_per_completed": agg["pooled_ue_energy_per_completed_task_j"],
        "violation_rate": agg["pooled_deadline_violation_fraction"],
        "wasted_energy_frac": agg["pooled_wasted_ue_energy_fraction"],
        "offload_frac": agg["pooled_offloaded_fraction"],
    }


def run_ablation_ladder(cache_path: Path, workers: int = 10) -> dict:
    """8-stage unified component ablation ladder across 10 seeds x 20 episodes."""
    stages = {
        "L0_Original_QECO": (None, "frozen"),
        "L1_Feas_Energy_Only": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=False),
            "frozen",
        ),
        "L2_Plus_Waste_Fallback": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True),
            "frozen",
        ),
        "L3_Plus_Edge_Balance": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True),
            "frozen",
        ),
        "L3b_Slack_Pricing_Variant": (
            dict(lambda_slack=0.08, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True),
            "frozen",
        ),
        "L4_ZeroRetrain_QShield": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.06, use_q_guidance=True, use_stress_gate=True, gate_mode="nominal", use_waste_fallback=True),
            "frozen",
        ),
        "L5_CoTrained_QShield": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=DEFAULT_GAMMA_IN, use_q_guidance=True, use_stress_gate=True, gate_mode="envelope", use_waste_fallback=True),
            "cotrained",
        ),
        "L6_CoTrained_Online_EWMA": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=DEFAULT_GAMMA_IN, use_q_guidance=True, use_stress_gate=True, gate_mode="envelope", use_innovation_gate=True, use_waste_fallback=True),
            "cotrained",
        ),
    }
    tasks = []
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        cap = STRESS_CAPS[st]
        for sname, (kw, bbone) in stages.items():
            for si, seed in enumerate(WORKLOAD_SEEDS):
                tasks.append((si, seed, st, cap, sname, kw, bbone, 20, str(cache_path)))

    print(f"[Ablation] Running {len(tasks)} tasks...", flush=True)
    t0 = time.perf_counter()
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_run_ablation_worker, tasks):
            recs.append(r)

    summary, deltas = {}, {}
    stage_order = list(stages.keys())
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        summary[st] = {}
        for sn in stage_order:
            sub = sorted([r for r in recs if r["stress"] == st and r["stage"] == sn], key=lambda r: WORKLOAD_SEEDS.index(r["seed"]))
            summary[st][sn] = {
                m: seed_stats_full([r[m] for r in sub])
                for m in ("ue_energy_j", "j_per_completed", "violation_rate", "wasted_energy_frac", "offload_frac")
            }
        deltas[st] = {}
        delta_pairs = [
            ("L1_Feas_Energy_Only", "L0_Original_QECO"),
            ("L2_Plus_Waste_Fallback", "L1_Feas_Energy_Only"),
            ("L3_Plus_Edge_Balance", "L2_Plus_Waste_Fallback"),
            ("L3b_Slack_Pricing_Variant", "L3_Plus_Edge_Balance"),
            ("L4_ZeroRetrain_QShield", "L3_Plus_Edge_Balance"),
            ("L5_CoTrained_QShield", "L3_Plus_Edge_Balance"),
            ("L5_CoTrained_QShield", "L4_ZeroRetrain_QShield"),
            ("L6_CoTrained_Online_EWMA", "L5_CoTrained_QShield"),
            ("L5_CoTrained_QShield", "L0_Original_QECO"),
        ]
        for a, b in delta_pairs:
            deltas[st][f"{a}_minus_{b}"] = {
                m: paired_with_effect_size(summary[st][a][m]["seed_means"], summary[st][b][m]["seed_means"])
                for m in ("ue_energy_j", "j_per_completed", "violation_rate", "wasted_energy_frac")
            }

    print(f"[Ablation] Completed in {time.perf_counter()-t0:.1f}s!", flush=True)
    return {"stage_order": stage_order, "summary": summary, "incremental_deltas": deltas}


def _run_sens_worker(args) -> dict:
    sweep_name, param_val, stress_name, cap, qs_kwargs, backbone, seeds, n_ep, cache_str = args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if backbone == "frozen" else None
    cotrained_models = _load_cotrained_qshield_models() if backbone == "cotrained" else None
    seed_rows = []
    for si, seed in enumerate(seeds):
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_lstm()
        rng = np.random.default_rng(seed)
        workloads = [generate_workload(rng) for _ in range(n_ep)]
        env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
        env.ue_energy_state = fixed_state.copy()
        env.tran_cap_ue[:] = cap * env.duration
        env.accounting = EpisodeAccounting("power_time_v1")
        qs = QShieldSelector(**qs_kwargs)
        co_model = cotrained_models[si % len(cotrained_models)] if cotrained_models is not None else None
        rows = []
        for ep, (sizes, dens) in enumerate(workloads):
            obs, lstm = env.reset(sizes.copy(), dens.copy())
            qs.reset_episode()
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
                elif co_model is not None and len(active) > 0:
                    ob = np.stack([build_stress_qeco_obs(env, int(u), cap) for u in active])
                    qb = co_model.q_values_batch(ob)
                    for i, u in enumerate(active):
                        u_int = int(u)
                        q_vecs[u_int] = qb[i]
                        actions[u_int] = int(np.argmax(qb[i]))
                for u in active:
                    u = int(u)
                    actions[u], _ = qs.select(env, u, actions[u], q_values=q_vecs.get(u))
                obs, lstm, done = env.step(actions)
                if frozen_policies is not None:
                    for u, p in enumerate(frozen_policies):
                        p.update_lstm(lstm[u])
            rows.append(env.accounting.summarize(env, ep))
        agg = aggregate(rows)
        seed_rows.append({
            "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
            "j_per_completed": agg["pooled_ue_energy_per_completed_task_j"],
            "violation_rate": agg["pooled_deadline_violation_fraction"],
            "wasted_energy_frac": agg["pooled_wasted_ue_energy_fraction"],
        })
    return {
        "sweep": sweep_name,
        "param": param_val,
        "stress": stress_name,
        **{m: seed_stats_full([r[m] for r in seed_rows]) for m in ("ue_energy_j", "j_per_completed", "violation_rate", "wasted_energy_frac")},
    }


def run_hyperparameter_sensitivity(cache_path: Path, workers: int = 10) -> dict:
    """Hyperparameter sensitivity for both Zero-Retrain and Co-Trained Q-Shield."""
    seeds = WORKLOAD_SEEDS[:5]
    tasks = []
    for st in ("Normal", "Medium", "High"):
        cap = STRESS_CAPS[st]
        for gq in (0.0, 0.02, 0.06, 0.12, 0.25):
            tasks.append(("gamma_q_gated", gq, st, cap, dict(lambda_slack=0.0, gamma_q=gq, use_q_guidance=(gq > 0), use_stress_gate=True, gate_mode="nominal"), "frozen", seeds, 15, str(cache_path)))
            tasks.append(("gamma_q_ungated", gq, st, cap, dict(lambda_slack=0.0, gamma_q=gq, use_q_guidance=(gq > 0), use_stress_gate=False), "frozen", seeds, 15, str(cache_path)))
        for ls in (0.0, 0.04, 0.08, 0.16, 0.30):
            tasks.append(("lambda_slack", ls, st, cap, dict(lambda_slack=ls, gamma_q=DEFAULT_GAMMA_IN, gate_mode="envelope"), "cotrained", seeds, 15, str(cache_path)))
        for lb in (0.0, 0.03, 0.06, 0.15):
            tasks.append(("lambda_edge_balance", lb, st, cap, dict(lambda_slack=0.0, lambda_edge_balance=lb, gamma_q=DEFAULT_GAMMA_IN, gate_mode="envelope"), "cotrained", seeds, 15, str(cache_path)))

    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        cap = STRESS_CAPS[st]
        for g_in in (0.0, 0.12, 0.22, 0.30, 0.38, 0.50):
            tasks.append(("gamma_in_cotrained_envelope", g_in, st, cap, dict(lambda_slack=0.0, gamma_q=g_in, use_q_guidance=(g_in > 0), use_stress_gate=True, gate_mode="envelope"), "cotrained", seeds, 15, str(cache_path)))
            tasks.append(("gamma_in_cotrained_ungated", g_in, st, cap, dict(lambda_slack=0.0, gamma_q=g_in, use_q_guidance=(g_in > 0), use_stress_gate=False), "cotrained", seeds, 15, str(cache_path)))

    print(f"[Sensitivity] Running {len(tasks)} parameter-sweep tasks...", flush=True)
    t0 = time.perf_counter()
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_run_sens_worker, tasks):
            results.setdefault(r["sweep"], {}).setdefault(r["stress"], []).append(r)
    for sw in results:
        for st in results[sw]:
            results[sw][st].sort(key=lambda x: x["param"])
    print(f"[Sensitivity] Completed in {time.perf_counter()-t0:.1f}s!", flush=True)
    return results


def _run_robustness_worker(args) -> dict:
    """Worker for R1 (step-drop), R2 (noisy capacity), R3 (unseen adversarial oscillation), EWMA sweep."""
    test_name, variant, policy_name, seed_idx, seed, n_ep, cache_str, extra = args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if policy_name in (
        "Original_QECO", "Q_Shield_Oracle", "Q_Shield_Online", "Q_Shield_Noisy"
    ) else None
    stress_model = _load_stress_qeco_models()[seed_idx % 10] if policy_name in (
        "Stress_QECO_Oracle", "Stress_QECO_Noisy"
    ) else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if policy_name in (
        "Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_Online", "Q_Shield_CoTrained_Noisy"
    ) else None

    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(seed + 99991)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")
    old_sel = StressAwareSelector()
    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield()

    alpha_down = extra.get("alpha_down", 0.50)
    alpha_up = extra.get("alpha_up", 0.25)
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=14.0, alpha_down=alpha_down, alpha_up=alpha_up)

    if test_name == "R1_StepDrop":
        ep_caps = np.full(Config.N_TIME, 14.0)
        ep_caps[35:75] = 6.326878361484239
    elif test_name == "R2_NoisyCap":
        ep_caps = np.full(Config.N_TIME, float(extra["base_cap"]))
    elif test_name == "R3_AdversarialOsc":
        pattern = [14.0, 5.0, 11.0, 4.5, 13.0, 6.0, 14.0, 5.5]
        ep_caps = np.array([pattern[(t // 15) % len(pattern)] for t in range(Config.N_TIME)], dtype=float)
    elif test_name == "EWMA_Sweep":
        ep_caps = np.asarray(extra["cap_series"], dtype=float)
    else:
        raise ValueError(test_name)

    sigma = float(extra.get("noise_sigma", 0.0))
    rows = []
    cap_errs = []
    step_track_true = np.zeros(Config.N_TIME)
    step_track_est = np.zeros(Config.N_TIME)
    step_track_inn = np.zeros(Config.N_TIME)
    g_slot = 0

    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        old_sel.reset_episode()
        qs_zero.reset_episode()
        qs_co.reset_episode()
        if test_name == "R1_StepDrop":
            est.reset(14.0)
        done = False
        while not done:
            t = env.time_count
            true_cap = float(ep_caps[g_slot % len(ep_caps)]) if test_name == "EWMA_Sweep" else float(ep_caps[t])
            env.tran_cap_ue[:] = true_cap * env.duration
            noisy_cap = float(np.clip(true_cap * (1.0 + noise_rng.normal(0.0, sigma)), 2.5, 20.0)) if sigma > 0 else true_cap

            if test_name == "R1_StepDrop" and policy_name == "Q_Shield_CoTrained_Online":
                step_track_true[t] += true_cap
                step_track_est[t] += est.global_estimate
                step_track_inn[t] += est.global_innovation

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
            elif stress_model is not None and len(active) > 0:
                c_in = noisy_cap if policy_name == "Stress_QECO_Noisy" else true_cap
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_in) for u in active])
                qb = stress_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    actions[int(u)] = int(np.argmax(qb[i]))
            elif cotrained_model is not None and len(active) > 0:
                if policy_name == "Q_Shield_CoTrained_Online":
                    c_list = [est.get_capacity(int(u)) for u in active]
                elif policy_name == "Q_Shield_CoTrained_Noisy":
                    c_list = [noisy_cap for _ in active]
                else:
                    c_list = [true_cap for _ in active]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active, c_list)])
                qb = cotrained_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    u_int = int(u)
                    q_vecs[u_int] = qb[i]
                    actions[u_int] = int(np.argmax(qb[i]))

            for u in active:
                u = int(u)
                if policy_name == "Greedy_Oracle":
                    ests = [old_sel.estimate_local(env, u)] + [old_sel.estimate_edge(env, u, e) for e in range(2)]
                    feas = [x for x in ests if x["feasible"]]
                    if feas:
                        be = min(x["objective_energy"] for x in feas)
                        actions[u] = min((x for x in feas if x["objective_energy"] <= be + 1e-12), key=lambda x: x["action"])["action"]
                    else:
                        actions[u] = min(ests, key=lambda x: (x.get("predicted_delay_slots", 999), x["action"]))["action"]
                elif policy_name == "Greedy_Noisy":
                    ests = [qs_zero.estimate_local_detailed(env, u)] + [qs_zero.estimate_edge_detailed(env, u, e, capacity_override_per_sec=noisy_cap) for e in range(2)]
                    feas = [x for x in ests if x["feasible"]]
                    if feas:
                        be = min(x["objective_energy"] for x in feas)
                        actions[u] = min((x for x in feas if x["objective_energy"] <= be + 1e-12), key=lambda x: x["action"])["action"]
                    else:
                        actions[u] = min(ests, key=lambda x: (x.get("predicted_delay_slots", 999), x["action"]))["action"]
                elif policy_name == "Q_Shield_Oracle":
                    actions[u], _ = qs_zero.select(env, u, actions[u], q_values=q_vecs.get(u))
                elif policy_name == "Q_Shield_Online":
                    actions[u], _ = qs_zero.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=est.get_capacity(u),
                        capacity_innovation=est.get_innovation(u),
                    )
                elif policy_name == "Q_Shield_Noisy":
                    actions[u], _ = qs_zero.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=noisy_cap)
                elif policy_name == "Q_Shield_CoTrained_Oracle":
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u))
                elif policy_name == "Q_Shield_CoTrained_Online":
                    actions[u], _ = qs_co.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=est.get_capacity(u),
                        capacity_innovation=est.get_innovation(u),
                    )
                elif policy_name == "Q_Shield_CoTrained_Noisy":
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=noisy_cap)

            obs, lstm, done = env.step(actions)
            if policy_name in ("Q_Shield_Online", "Q_Shield_CoTrained_Online"):
                est.update_from_accounting(env, t)
                cap_errs.append(abs(est.global_estimate - true_cap))
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))

    agg = aggregate(rows)
    res = {
        "test": test_name,
        "variant": variant,
        "policy": policy_name,
        "seed": seed,
        "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
        "j_per_completed": agg["pooled_ue_energy_per_completed_task_j"],
        "violation_rate": agg["pooled_deadline_violation_fraction"],
        "wasted_energy_frac": agg["pooled_wasted_ue_energy_fraction"],
        "capacity_mae": float(np.mean(cap_errs)) if cap_errs else None,
    }
    if test_name == "R1_StepDrop" and policy_name == "Q_Shield_CoTrained_Online":
        res["step_track_true"] = (step_track_true / n_ep).tolist()
        res["step_track_est"] = (step_track_est / n_ep).tolist()
        res["step_track_inn"] = (step_track_inn / n_ep).tolist()
    return res


def run_robustness_suite(cache_path: Path, workers: int = 10) -> dict:
    dyn = _build_dynamic_traffic_traces()
    a_series = dyn["traces"]["a_day1_validation_burst"].tolist()
    tasks = []

    dyn_pols = (
        "Original_QECO", "Greedy_Oracle", "Stress_QECO_Oracle",
        "Q_Shield_Oracle", "Q_Shield_Online",
        "Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_Online",
    )
    for pol in dyn_pols:
        for si, seed in enumerate(WORKLOAD_SEEDS):
            tasks.append(("R1_StepDrop", "step_14_to_6.33_to_14", pol, si, seed, 20, str(cache_path), {}))

    noisy_pols = ("Q_Shield_CoTrained_Noisy", "Q_Shield_Noisy", "Greedy_Noisy", "Stress_QECO_Noisy")
    for st_lbl, bcap in (("Medium", STRESS_CAPS["Medium"]), ("High", STRESS_CAPS["High"])):
        for sig in (0.0, 0.05, 0.10, 0.20, 0.30):
            for pol in noisy_pols:
                for si, seed in enumerate(WORKLOAD_SEEDS[:5]):
                    tasks.append(("R2_NoisyCap", f"{st_lbl}_sigma_{sig:.2f}", pol, si, seed, 15, str(cache_path), {"base_cap": bcap, "noise_sigma": sig}))

    for pol in dyn_pols:
        for si, seed in enumerate(WORKLOAD_SEEDS):
            tasks.append(("R3_AdversarialOsc", "osc_4.5_to_14", pol, si, seed, 20, str(cache_path), {}))

    for ad, au in ((0.20, 0.10), (0.35, 0.20), (0.50, 0.25), (0.70, 0.40)):
        for si, seed in enumerate(WORKLOAD_SEEDS[:5]):
            tasks.append(("EWMA_Sweep", f"ad{ad:.2f}_au{au:.2f}", "Q_Shield_CoTrained_Online", si, seed, 15, str(cache_path), {"alpha_down": ad, "alpha_up": au, "cap_series": a_series}))

    print(f"[Robustness] Running {len(tasks)} stress-test tasks...", flush=True)
    t0 = time.perf_counter()
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_run_robustness_worker, tasks):
            recs.append(r)
    print(f"[Robustness] Completed in {time.perf_counter()-t0:.1f}s!", flush=True)

    out = {"R1_StepDrop": {}, "R2_NoisyCap": {}, "R3_AdversarialOsc": {}, "EWMA_Sweep": {}}
    metrics = ("ue_energy_j", "j_per_completed", "violation_rate", "wasted_energy_frac")

    for tname in ("R1_StepDrop", "R3_AdversarialOsc"):
        for pol in dyn_pols:
            sub = sorted([r for r in recs if r["test"] == tname and r["policy"] == pol], key=lambda r: WORKLOAD_SEEDS.index(r["seed"]))
            out[tname][pol] = {m: seed_stats_full([r[m] for r in sub]) for m in metrics}
            if sub[0]["capacity_mae"] is not None:
                out[tname][pol]["capacity_mae"] = seed_stats_full([r["capacity_mae"] for r in sub])
            if tname == "R1_StepDrop" and pol == "Q_Shield_CoTrained_Online":
                out[tname]["ewma_tracking_trajectory"] = {
                    "slots": list(range(Config.N_TIME)),
                    "true_capacity": np.mean([r["step_track_true"] for r in sub], axis=0).tolist(),
                    "estimated_capacity_mean": np.mean([r["step_track_est"] for r in sub], axis=0).tolist(),
                    "estimated_capacity_sd": np.std([r["step_track_est"] for r in sub], axis=0, ddof=1).tolist(),
                    "innovation_mean": np.mean([r["step_track_inn"] for r in sub], axis=0).tolist(),
                }
        for cname, pa, pb in (
            ("paired_CoTrained_Online_vs_Original", "Q_Shield_CoTrained_Online", "Original_QECO"),
            ("paired_CoTrained_Online_vs_Greedy_Oracle", "Q_Shield_CoTrained_Online", "Greedy_Oracle"),
            ("paired_CoTrained_Oracle_vs_Greedy_Oracle", "Q_Shield_CoTrained_Oracle", "Greedy_Oracle"),
            ("paired_CoTrained_Oracle_vs_StressQECO_Oracle", "Q_Shield_CoTrained_Oracle", "Stress_QECO_Oracle"),
            ("paired_CoTrained_Oracle_vs_ZeroRetrain_Oracle", "Q_Shield_CoTrained_Oracle", "Q_Shield_Oracle"),
            ("paired_QShield_Online_vs_Original", "Q_Shield_Online", "Original_QECO"),
            ("paired_QShield_Oracle_vs_Greedy_Oracle", "Q_Shield_Oracle", "Greedy_Oracle"),
        ):
            out[tname][cname] = {
                m: paired_with_effect_size(out[tname][pa][m]["seed_means"], out[tname][pb][m]["seed_means"])
                for m in ("j_per_completed", "violation_rate")
            }

    for st_lbl in ("Medium", "High"):
        out["R2_NoisyCap"][st_lbl] = {}
        for pol in noisy_pols:
            out["R2_NoisyCap"][st_lbl][pol] = []
            for sig in (0.0, 0.05, 0.10, 0.20, 0.30):
                var = f"{st_lbl}_sigma_{sig:.2f}"
                sub = [r for r in recs if r["test"] == "R2_NoisyCap" and r["variant"] == var and r["policy"] == pol]
                out["R2_NoisyCap"][st_lbl][pol].append({
                    "sigma": sig,
                    **{m: seed_stats_full([r[m] for r in sub]) for m in metrics},
                })

    for ad, au in ((0.20, 0.10), (0.35, 0.20), (0.50, 0.25), (0.70, 0.40)):
        var = f"ad{ad:.2f}_au{au:.2f}"
        sub = [r for r in recs if r["test"] == "EWMA_Sweep" and r["variant"] == var]
        out["EWMA_Sweep"][var] = {
            "alpha_down": ad,
            "alpha_up": au,
            "capacity_mae": seed_stats_full([r["capacity_mae"] for r in sub]),
            **{m: seed_stats_full([r[m] for r in sub]) for m in metrics},
        }
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _export_frozen_qeco_cache()
    t0 = time.perf_counter()
    ablation = run_ablation_ladder(cache_path, workers=10)
    sensitivity = run_hyperparameter_sensitivity(cache_path, workers=10)
    robustness = run_robustness_suite(cache_path, workers=10)

    payload = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ablation_ladder": ablation,
        "hyperparameter_sensitivity": sensitivity,
        "robustness": robustness,
    }
    out_path = OUT_DIR / "qshield_ablation_sensitivity_robustness.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete sensitivity/ablation/robustness suite in {payload['elapsed_seconds']}s -> {out_path}", flush=True)

    print("\n=== 8-STAGE ABLATION LADDER (Medium Stress, 10 seeds) ===")
    for sn in ablation["stage_order"]:
        d = ablation["summary"]["Medium"][sn]
        print(f"  {sn:26s} | UE={d['ue_energy_j']['mean']:6.2f}J | J/c={d['j_per_completed']['mean']:.4f} | Viol={100*d['violation_rate']['mean']:5.2f}% | Waste={100*d['wasted_energy_frac']['mean']:5.2f}%")

    print("\n=== R1 STEP DROP (14 -> 6.33 -> 14, 10 seeds) ===")
    for pol in ("Original_QECO", "Greedy_Oracle", "Stress_QECO_Oracle", "Q_Shield_Oracle", "Q_Shield_Online", "Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_Online"):
        d = robustness["R1_StepDrop"][pol]
        mae = f" | MAE={d['capacity_mae']['mean']:.2f}" if "capacity_mae" in d else ""
        print(f"  {pol:26s} | UE={d['ue_energy_j']['mean']:6.2f}J | J/c={d['j_per_completed']['mean']:.4f} | Viol={100*d['violation_rate']['mean']:5.2f}%{mae}")

    print("\n=== R3 ADVERSARIAL OSCILLATION (10 seeds) ===")
    for pol in ("Original_QECO", "Greedy_Oracle", "Stress_QECO_Oracle", "Q_Shield_Oracle", "Q_Shield_Online", "Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_Online"):
        d = robustness["R3_AdversarialOsc"][pol]
        mae = f" | MAE={d['capacity_mae']['mean']:.2f}" if "capacity_mae" in d else ""
        print(f"  {pol:26s} | UE={d['ue_energy_j']['mean']:6.2f}J | J/c={d['j_per_completed']['mean']:.4f} | Viol={100*d['violation_rate']['mean']:5.2f}%{mae}")


if __name__ == "__main__":
    main()
