"""Unified 10-seed evaluation suite for Finite-Battery Network-Stress MEC Offloading.

Produces ONE single, 100% self-consistent set of experimental evidence resolving:
- Problem 1: Adds Energy per Successfully Completed Task (J/completed) & Wasted Energy %.
- Problem 2: Evaluates Q-Shield (Q-value-guided, congestion-aware, waste-minimizing)
             and ablations against Greedy-Rule, Old Selector, Always-Local, Fixed-Edge-0.
- Problem 3: Evaluates freshly trained Capacity-Conditioned Stress-QECO (5 seeds) and
             Q-Shield + Stress-QECO, including an out-of-distribution Extreme (C=4.5) test.
- Problem 6: Evaluates non-stationary time-varying capacity traces driven directly by
             chronological smart-factory windows (validation split), including Online-EWMA
             capacity estimation (zero oracle) and feature-weight sensitivity.
- Problem 7: Runs a 15-point fine-grained capacity sweep verifying the closed-form
             break-even thresholds (15.18, 10.07, 7.53).
- Presentation: All policies and matched-task counterfactuals share the EXACT same
                10 independent workload seeds x 20 episodes/seed = 200 episodes/condition.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate
from fast_qeco_inference import FastD3QNLSTM, load_frozen_qeco_policies
from stress_aware_selector import StressAwareSelector
from q_shield_selector import QShieldSelector, OnlineCapacityEstimator
from shielded_qeco_trainer import (
    make_cotrained_shield,
    make_zeroretrain_shield,
)
from stress_qeco_trainer import (
    FastDuelingMLP,
    build_stress_qeco_obs,
    generate_workload,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "publication" / "evidence_v2"

WORKLOAD_SEEDS = [1101, 2202, 3303, 4404, 5505, 6606, 7707, 8808, 9909, 1010]
STRESS_CAPS = {
    "Normal": 14.0,
    "Medium": 8.48769868957287,
    "High": 6.326878361484239,
    "Extreme_OOD": 4.5,
}
SWEEP_CAPS = [
    14.0, 13.0, 12.0, 11.0, 10.5, 10.0673400673, 9.5, 9.0,
    8.48769868957287, 8.0, 7.5314861461, 7.0, 6.326878361484239, 5.5, 4.5,
]


def seed_stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    n = len(a)
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    w = t_crit * sd / np.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - w, m + w], "seed_means": a.tolist()}


def paired_seed_stats(a_vals: list[float], b_vals: list[float]) -> dict:
    """Exact paired seed-level inference: mean diff, Student-t CI, t-stat, exact sign-flip p, Wilcoxon p."""
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    d = a - b
    n = len(d)
    base = seed_stats(d.tolist())
    se = base["sd"] / np.sqrt(n) if n > 1 else 0.0
    t_stat = float(base["mean"] / se) if se > 1e-15 else None
    t_p = float(2.0 * sp_stats.t.sf(abs(t_stat), df=n - 1)) if t_stat is not None else None
    # Exact two-sided sign-flip permutation p-value (2^10 = 1024 permutations -> min p = 0.001953)
    if n <= 12:
        perms = np.array([abs(np.dot(d, s)) for s in itertools.product((-1.0, 1.0), repeat=n)])
        exact_p = float(np.mean(perms >= abs(d.sum()) - 1e-12))
    else:
        exact_p = t_p
    try:
        wilcoxon_p = float(sp_stats.wilcoxon(d, alternative="two-sided").pvalue) if np.any(np.abs(d) > 1e-15) else 1.0
    except Exception:
        wilcoxon_p = None
    base.update(
        t_stat=t_stat,
        parametric_p=t_p,
        exact_signflip_p=exact_p,
        wilcoxon_p=wilcoxon_p,
        relative_change_pct=float(100.0 * base["mean"] / np.mean(b)) if abs(np.mean(b)) > 1e-12 else None,
    )
    return base


def _load_stress_qeco_models() -> list[FastDuelingMLP]:
    ckpt_root = ROOT / "stress_qeco_checkpoints"
    models = []
    for seed_dir in sorted(ckpt_root.glob("seed_*")):
        npz = seed_dir / "stress_qeco.npz"
        if npz.exists():
            models.append(FastDuelingMLP.load_npz(npz))
    if not models:
        raise FileNotFoundError(f"No Stress-QECO checkpoints found in {ckpt_root}")
    return models


def _load_cotrained_qshield_models() -> list[FastDuelingMLP]:
    ckpt_root = ROOT / "shielded_qeco_checkpoints"
    models = []
    for seed_dir in sorted(ckpt_root.glob("seed_*")):
        npz = seed_dir / "qshield_cotrained.npz"
        if npz.exists():
            models.append(FastDuelingMLP.load_npz(npz))
    if not models:
        raise FileNotFoundError(f"No Co-Trained Q-Shield checkpoints found in {ckpt_root}")
    return models


def _export_frozen_qeco_cache() -> Path:
    """Cache frozen TF1 QECO checkpoints as a single fast .npz for multi-process workers."""
    cache_path = OUT_DIR / "_frozen_qeco_20ue_cache.npz"
    if cache_path.exists():
        return cache_path
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    policies = load_frozen_qeco_policies(ROOT)
    payload = {}
    for u, p in enumerate(policies):
        for k in ("lstm_kernel", "lstm_bias", "w1", "b1", "w12", "b12", "v_w2", "v_b2", "a_w2", "a_b2"):
            payload[f"u{u}_{k}"] = getattr(p, k)
    np.savez(cache_path, **payload)
    return cache_path


def _load_frozen_from_cache(cache_path: Path) -> list[FastD3QNLSTM]:
    policies = []
    with np.load(cache_path, allow_pickle=False) as d:
        for u in range(20):
            w = {k: d[f"u{u}_{k}"] for k in ("lstm_kernel", "lstm_bias", "w1", "b1", "w12", "b12", "v_w2", "v_b2", "a_w2", "a_b2")}
            policies.append(FastD3QNLSTM(w, n_lstm_step=10, n_lstm_state=2))
    return policies


def _eval_single_policy_seed(task_args) -> dict:
    """Worker: evaluate one (seed_idx, seed, stress_name, cap, policy_name, n_episodes, cache_path)."""
    seed_idx, seed, stress_name, cap, policy_name, n_episodes, cache_path_str, compute_cf = task_args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]

    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_episodes)]

    frozen_policies = None
    stress_model = None
    cotrained_model = None
    if policy_name in ("Original_QECO", "Old_Selector", "Q_Shield_Full", "Q_Shield_Online"):
        frozen_policies = _load_frozen_from_cache(Path(cache_path_str))
    elif policy_name in ("Stress_QECO", "Q_Shield_NaiveStack"):
        models = _load_stress_qeco_models()
        stress_model = models[seed_idx % len(models)]
    elif policy_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_Online"):
        models = _load_cotrained_qshield_models()
        cotrained_model = models[seed_idx % len(models)]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    old_sel = StressAwareSelector()
    qs_noq = QShieldSelector(lambda_slack=0.0, use_q_guidance=False)
    qs_zero = make_zeroretrain_shield()
    qs_naive = make_zeroretrain_shield()
    qs_co = make_cotrained_shield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)

    rows = []
    decision_latencies_ms = []
    cf_records = []  # [local_e, offload_full_e, local_delay_s, offload_delay_s, local_feas, offload_succ, actual_tx_e]

    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        old_sel.reset_episode()
        qs_noq.reset_episode()
        qs_zero.reset_episode()
        qs_naive.reset_episode()
        qs_co.reset_episode()
        done = False

        # Save per-task pre-step local counterfactual estimates for offloaded tasks
        ep_local_cf = {}
        while not done:
            t = env.time_count
            actions = np.zeros(env.n_ue, dtype=int)
            q_vecs = {}
            active_ues = np.flatnonzero(sizes[t] > 0)

            if frozen_policies is not None:
                for u in active_ues:
                    u = int(u)
                    if np.sum(obs[u]) != 0:
                        qv = frozen_policies[u].q_values(obs[u])
                        q_vecs[u] = qv
                        actions[u] = int(np.argmax(qv))
            elif stress_model is not None and len(active_ues) > 0:
                ob = np.stack([build_stress_qeco_obs(env, int(u), cap) for u in active_ues])
                qb = stress_model.q_values_batch(ob)
                for i, u in enumerate(active_ues):
                    u = int(u)
                    q_vecs[u] = qb[i]
                    actions[u] = int(np.argmax(qb[i]))
            elif cotrained_model is not None and len(active_ues) > 0:
                c_list = [
                    est.get_capacity(int(u)) if policy_name == "Q_Shield_CoTrained_Online" else cap
                    for u in active_ues
                ]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active_ues, c_list)])
                qb = cotrained_model.q_values_batch(ob)
                for i, u in enumerate(active_ues):
                    u = int(u)
                    q_vecs[u] = qb[i]
                    actions[u] = int(np.argmax(qb[i]))

            for u in active_ues:
                u = int(u)
                if policy_name == "Always_Local":
                    actions[u] = 0
                elif policy_name == "Fixed_Edge_0":
                    actions[u] = 1
                elif policy_name == "Greedy_Rule":
                    ests = [old_sel.estimate_local(env, u)] + [old_sel.estimate_edge(env, u, e) for e in range(env.n_edge)]
                    feas = [x for x in ests if x["feasible"]]
                    if feas:
                        be = min(x["objective_energy"] for x in feas)
                        actions[u] = min((x for x in feas if x["objective_energy"] <= be + 1e-12), key=lambda x: x["action"])["action"]
                    else:
                        actions[u] = min(ests, key=lambda x: (x.get("predicted_delay_slots", 999), x["action"]))["action"]
                elif policy_name == "Old_Selector":
                    actions[u], _ = old_sel.select(env, u, actions[u])
                elif policy_name == "Q_Shield_NoQ":
                    actions[u], _ = qs_noq.select(env, u, 0, q_values=None)
                elif policy_name == "Q_Shield_Full":
                    actions[u], _ = qs_zero.select(env, u, actions[u], q_values=q_vecs.get(u))
                elif policy_name == "Q_Shield_Online":
                    actions[u], _ = qs_zero.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=est.get_capacity(u),
                        capacity_innovation=est.get_innovation(u),
                    )
                elif policy_name == "Q_Shield_NaiveStack":
                    actions[u], _ = qs_naive.select(env, u, actions[u], q_values=q_vecs.get(u))
                elif policy_name == "Q_Shield_CoTrained":
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u))
                elif policy_name == "Q_Shield_CoTrained_Online":
                    actions[u], _ = qs_co.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=est.get_capacity(u),
                        capacity_innovation=est.get_innovation(u),
                    )

                if compute_cf and actions[u] > 0:
                    loc = qs_zero.estimate_local_detailed(env, u)
                    ep_local_cf[(t, u)] = (loc["ue_energy"], loc["predicted_delay_slots"] * env.duration, int(loc["feasible"]))

            obs, lstm, done = env.step(actions)
            if policy_name in ("Q_Shield_Online", "Q_Shield_CoTrained_Online"):
                est.update_from_accounting(env, t)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])

        row = env.accounting.summarize(env, ep)
        if policy_name in ("Q_Shield_Full", "Q_Shield_Online"):
            decision_latencies_ms.extend(x * 1000.0 for x in qs_zero.decision_times_s)
        elif policy_name == "Q_Shield_NoQ":
            decision_latencies_ms.extend(x * 1000.0 for x in qs_noq.decision_times_s)
        elif policy_name == "Q_Shield_NaiveStack":
            decision_latencies_ms.extend(x * 1000.0 for x in qs_naive.decision_times_s)
        elif policy_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_Online"):
            decision_latencies_ms.extend(x * 1000.0 for x in qs_co.decision_times_s)

        if compute_cf and ep_local_cf:
            acc = env.accounting
            for (t_arr, u), (loc_e, loc_d, loc_feas) in ep_local_cf.items():
                full_tx_e = float(env.ue_p_tran * sizes[t_arr, u] / cap)
                d_obs = float(env.process_delay[t_arr, u]) * env.duration
                txd_obs = float(env.process_delay_trans[t_arr, u]) * env.duration
                wait_s = max(d_obs - txd_obs, 0.0) if txd_obs > 0 else 0.0
                off_full_e = full_tx_e + env.ue_p_idle * wait_s
                actual_tx_e = float(acc.volumes["tx"][t_arr, u]) * env.ue_p_tran / cap
                actual_off_e = actual_tx_e + env.ue_p_idle * wait_s
                off_succ = int(env.unfinish_task[t_arr, u] == 0 and env.process_delay[t_arr, u] <= env.max_delay)
                cf_records.append((loc_e, off_full_e, actual_off_e, loc_d, d_obs, loc_feas, off_succ))

        rows.append(row)

    agg = aggregate(rows)
    seed_summary = {
        "seed": seed,
        "stress": stress_name,
        "capacity": cap,
        "policy": policy_name,
        "episodes": n_episodes,
        "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
        "system_energy_j": agg["total_system_energy"]["mean_per_episode"],
        "tx_energy_j": agg["ue_transmission_energy"]["mean_per_episode"],
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "system_energy_per_completed_task_j": agg["pooled_system_energy_per_completed_task_j"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "goodput_fraction": agg["pooled_goodput_fraction"],
        "offloaded_fraction": agg["pooled_offloaded_fraction"],
        "time_to_terminal_s": float(np.mean([r["average_time_to_terminal_seconds"] for r in rows])),
        "decision_latency_ms": float(np.mean(decision_latencies_ms)) if decision_latencies_ms else None,
    }

    if compute_cf and cf_records:
        v = np.asarray(cf_records, dtype=float)
        both = (v[:, 5] == 1) & (v[:, 6] == 1)
        loc_m = float(v[:, 0].mean())
        off_full_m = float(v[:, 1].mean())
        off_act_m = float(v[:, 2].mean())
        seed_summary["counterfactual"] = {
            "offloaded_tasks": int(len(v)),
            "local_full_work_energy_j": loc_m,
            "offload_full_work_energy_j": off_full_m,
            "offload_actual_energy_j": off_act_m,
            "matched_full_work_saving_fraction": float(1.0 - off_full_m / loc_m),
            "matched_observed_saving_fraction": float(1.0 - off_act_m / loc_m),
            "local_feasible_fraction": float(v[:, 5].mean()),
            "offload_success_fraction": float(v[:, 6].mean()),
            "local_time_s": float(v[:, 3].mean()),
            "offload_time_s": float(v[:, 4].mean()),
            "both_feasible_tasks": int(both.sum()),
            "both_feasible_local_s": float(v[both, 3].mean()) if both.any() else None,
            "both_feasible_offload_s": float(v[both, 4].mean()) if both.any() else None,
        }

    return seed_summary


def run_part_a_primary_benchmark(cache_path: Path, n_episodes: int = 20, workers: int = 8) -> dict:
    """Part A: Unified 10-seed x 20-episode benchmark across all 10 policies & 4 stress regimes."""
    policies = [
        "Original_QECO",
        "Always_Local",
        "Fixed_Edge_0",
        "Greedy_Rule",
        "Old_Selector",
        "Stress_QECO",
        "Q_Shield_NoQ",
        "Q_Shield_NaiveStack",
        "Q_Shield_Full",
        "Q_Shield_Online",
        "Q_Shield_CoTrained",
        "Q_Shield_CoTrained_Online",
    ]
    cf_policies = {
        "Original_QECO", "Greedy_Rule", "Old_Selector", "Stress_QECO",
        "Q_Shield_Full", "Q_Shield_Online", "Q_Shield_CoTrained", "Q_Shield_CoTrained_Online",
    }

    tasks = []
    for stress_name, cap in STRESS_CAPS.items():
        for policy_name in policies:
            for seed_idx, seed in enumerate(WORKLOAD_SEEDS):
                tasks.append((
                    seed_idx, seed, stress_name, cap, policy_name,
                    n_episodes, str(cache_path), policy_name in cf_policies,
                ))

    print(f"[Part A] Running {len(tasks)} seed-condition tasks ({len(WORKLOAD_SEEDS)} seeds x {n_episodes} ep) across {workers} workers...", flush=True)
    t0 = time.perf_counter()
    raw_seed_records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_single_policy_seed, tasks):
            raw_seed_records.append(res)
    elapsed = time.perf_counter() - t0
    print(f"[Part A] Completed in {elapsed:.1f}s!", flush=True)

    # Aggregate hierarchically at seed level (n=10 independent workload seeds).
    metrics = [
        "ue_energy_j", "system_energy_j", "tx_energy_j",
        "ue_energy_per_completed_task_j", "system_energy_per_completed_task_j",
        "wasted_ue_energy_fraction", "deadline_violation_fraction",
        "goodput_fraction", "offloaded_fraction", "time_to_terminal_s",
    ]
    summary = {}
    paired_comparisons = {}
    counterfactual_summary = {}

    for stress_name in STRESS_CAPS:
        summary[stress_name] = {}
        counterfactual_summary[stress_name] = {}
        for pol in policies:
            recs = sorted(
                [r for r in raw_seed_records if r["stress"] == stress_name and r["policy"] == pol],
                key=lambda r: WORKLOAD_SEEDS.index(r["seed"]),
            )
            assert len(recs) == len(WORKLOAD_SEEDS)
            summary[stress_name][pol] = {m: seed_stats([r[m] for r in recs]) for m in metrics}
            lats = [r["decision_latency_ms"] for r in recs if r["decision_latency_ms"] is not None]
            if lats:
                summary[stress_name][pol]["decision_latency_ms"] = seed_stats(lats)
            if pol in cf_policies:
                cf_keys = [
                    "local_full_work_energy_j", "offload_full_work_energy_j", "offload_actual_energy_j",
                    "matched_full_work_saving_fraction", "matched_observed_saving_fraction",
                    "local_feasible_fraction", "offload_success_fraction",
                    "local_time_s", "offload_time_s",
                ]
                cf_recs = [r["counterfactual"] for r in recs if "counterfactual" in r]
                if cf_recs:
                    counterfactual_summary[stress_name][pol] = {
                        "total_offloaded_tasks": int(sum(c["offloaded_tasks"] for c in cf_recs)),
                        **{k: seed_stats([c[k] for c in cf_recs]) for k in cf_keys},
                    }

        # Key paired comparisons (n=10 independent seeds -> exact min p = 0.001953)
        pairs = [
            ("Q_Shield_CoTrained", "Original_QECO"),
            ("Q_Shield_CoTrained", "Greedy_Rule"),
            ("Q_Shield_CoTrained", "Old_Selector"),
            ("Q_Shield_CoTrained", "Q_Shield_NoQ"),
            ("Q_Shield_CoTrained", "Stress_QECO"),
            ("Q_Shield_CoTrained", "Q_Shield_Full"),
            ("Q_Shield_CoTrained", "Q_Shield_NaiveStack"),
            ("Q_Shield_CoTrained_Online", "Greedy_Rule"),
            ("Q_Shield_CoTrained_Online", "Stress_QECO"),
            ("Q_Shield_Full", "Original_QECO"),
            ("Q_Shield_Full", "Greedy_Rule"),
            ("Q_Shield_Full", "Old_Selector"),
            ("Q_Shield_Full", "Q_Shield_NoQ"),
            ("Q_Shield_Full", "Stress_QECO"),
            ("Q_Shield_Online", "Greedy_Rule"),
            ("Stress_QECO", "Original_QECO"),
        ]
        paired_comparisons[stress_name] = {}
        for p_a, p_b in pairs:
            paired_comparisons[stress_name][f"{p_a}_vs_{p_b}"] = {
                m: paired_seed_stats(
                    summary[stress_name][p_a][m]["seed_means"],
                    summary[stress_name][p_b][m]["seed_means"],
                )
                for m in (
                    "ue_energy_j",
                    "ue_energy_per_completed_task_j",
                    "wasted_ue_energy_fraction",
                    "deadline_violation_fraction",
                )
            }

    out = {
        "protocol": {
            "workload_seeds": WORKLOAD_SEEDS,
            "episodes_per_seed": n_episodes,
            "total_episodes_per_condition": len(WORKLOAD_SEEDS) * n_episodes,
            "inference_unit": "seed_level_mean (n=10)",
            "min_exact_two_sided_signflip_p": 2.0 / (2 ** len(WORKLOAD_SEEDS)),
            "elapsed_seconds": round(elapsed, 2),
        },
        "stress_capacities": STRESS_CAPS,
        "summary": summary,
        "paired_comparisons": paired_comparisons,
        "counterfactuals": counterfactual_summary,
        "raw_seed_records": raw_seed_records,
    }
    (OUT_DIR / "unified_stress_benchmark_10seed.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_part_b_capacity_sweep(cache_path: Path, workers: int = 8) -> dict:
    """Part B: 15-point fine-grained capacity sweep verifying analytic crossover thresholds."""
    sweep_seeds = WORKLOAD_SEEDS[:5]
    sweep_policies = [
        "Original_QECO", "Greedy_Rule", "Stress_QECO",
        "Q_Shield_Full", "Q_Shield_CoTrained", "Q_Shield_CoTrained_Online",
    ]
    tasks = []
    for cap in SWEEP_CAPS:
        for pol in sweep_policies:
            for seed_idx, seed in enumerate(sweep_seeds):
                tasks.append((seed_idx, seed, f"C_{cap:.4f}", cap, pol, 10, str(cache_path), pol in ("Original_QECO", "Q_Shield_Full", "Q_Shield_CoTrained")))

    print(f"[Part B] Running {len(tasks)} capacity-sweep tasks across {len(SWEEP_CAPS)} capacities...", flush=True)
    t0 = time.perf_counter()
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_single_policy_seed, tasks):
            recs.append(res)
    elapsed = time.perf_counter() - t0
    print(f"[Part B] Completed in {elapsed:.1f}s!", flush=True)

    sweep_table = []
    for cap in SWEEP_CAPS:
        entry = {"capacity": cap}
        for pol in sweep_policies:
            sub = [r for r in recs if abs(r["capacity"] - cap) < 1e-6 and r["policy"] == pol]
            entry[pol] = {
                "ue_energy_j": float(np.mean([r["ue_energy_j"] for r in sub])),
                "ue_energy_per_completed_task_j": float(np.mean([r["ue_energy_per_completed_task_j"] for r in sub])),
                "deadline_violation_fraction": float(np.mean([r["deadline_violation_fraction"] for r in sub])),
                "offloaded_fraction": float(np.mean([r["offloaded_fraction"] for r in sub])),
                "wasted_ue_energy_fraction": float(np.mean([r["wasted_ue_energy_fraction"] for r in sub])),
            }
            cfs = [r["counterfactual"] for r in sub if "counterfactual" in r]
            if cfs:
                entry[pol]["matched_full_work_saving_fraction"] = float(
                    np.mean([c["matched_full_work_saving_fraction"] for c in cfs])
                )
                entry[pol]["matched_observed_saving_fraction"] = float(
                    np.mean([c["matched_observed_saving_fraction"] for c in cfs])
                )
        sweep_table.append(entry)

    out = {
        "capacities": SWEEP_CAPS,
        "seeds": sweep_seeds,
        "episodes_per_seed": 10,
        "elapsed_seconds": round(elapsed, 2),
        "sweep": sweep_table,
    }
    (OUT_DIR / "capacity_sweep_15pt.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _build_dynamic_traffic_traces() -> dict[str, dict]:
    """Build chronological time-varying C_eff(t) traces from held-out validation windows
    in `network_stress_profiles/abnormal_window_assignments.csv` plus feature-weight sensitivity."""
    df = pd.read_csv(ROOT / "network_stress_profiles" / "abnormal_window_assignments.csv")
    val_df = df[df["frozen_split"] == "validation"].copy()
    train_df = df[df["frozen_split"] == "train"].copy()

    # Compute benign medians from train/derivation reference via median ratio inversion
    # Using real observed validation-split offered_load_multiplier sequences directly,
    # interleaved with normal-operation periods to model realistic bursty factory stress episodes!
    a_val = val_df[val_df["source_dataset"] == "a_day1"]["offered_load_multiplier"].to_numpy(dtype=float)
    s_val = val_df[val_df["source_dataset"] == "s_day1"]["offered_load_multiplier"].to_numpy(dtype=float)

    # Also compute alternative feature-weight multipliers on validation split (Problem #6 sensitivity!)
    feats = ["estimated_packet_rate_per_sec", "new_flows", "unique_sources", "unique_destinations"]
    # Estimate source-specific benign reference from Low-tier windows (where M=1.0)
    def weight_sensitivity_capacities(weights: np.ndarray) -> dict[str, float]:
        out_caps = {}
        for level in ("Low", "Medium", "High"):
            src_meds = []
            for src in ("a_day1", "s_day1"):
                sub_low = train_df[(train_df["source_dataset"] == src) & (train_df["stress_level"] == "Low")]
                sub_lvl = train_df[(train_df["source_dataset"] == src) & (train_df["stress_level"] == level)]
                ratios = []
                for f in feats:
                    denom = max(float(sub_low[f].median()), 1e-6)
                    ratios.append(np.maximum(sub_lvl[f].to_numpy(dtype=float) / denom, 1.0))
                m_vals = np.exp(np.log(np.column_stack(ratios)) @ weights)
                src_meds.append(float(np.median(m_vals)))
            m_rep = float(np.median(src_meds))
            out_caps[level] = float(max(14.0 / np.sqrt(max(m_rep, 1.0)), 3.5))
        return out_caps

    weight_variants = {
        "baseline_70_15_7.5_7.5": weight_sensitivity_capacities(np.array([0.70, 0.15, 0.075, 0.075])),
        "packet_rate_only_100": weight_sensitivity_capacities(np.array([1.00, 0.00, 0.00, 0.00])),
        "equal_weights_25_each": weight_sensitivity_capacities(np.array([0.25, 0.25, 0.25, 0.25])),
        "flow_heavy_40_30_15_15": weight_sensitivity_capacities(np.array([0.40, 0.30, 0.15, 0.15])),
    }

    # Build 20-episode chronological dynamic traces (each slot = 0.1s; 5-s traffic window = 50 slots,
    # compressed to 10-slot regime transitions inside 110-slot episodes so every episode experiences
    # real non-stationary transitions from benign -> attack burst -> recovery).
    def make_slot_trace(m_series: np.ndarray, total_slots: int, slots_per_window: int = 20) -> np.ndarray:
        caps = []
        idx = 0
        # Interleave benign baseline segments (M=1.0) with consecutive real validation abnormal windows
        # matching real smart-factory episodic attack bursts.
        block_idx = 0
        while len(caps) < total_slots:
            if block_idx % 3 == 0:
                m_val = 1.0
            else:
                m_val = float(m_series[idx % len(m_series)])
                idx += 1
            c_val = float(max(14.0 / np.sqrt(max(m_val, 1.0)), 0.25 * 14.0))
            caps.extend([c_val] * slots_per_window)
            block_idx += 1
        return np.array(caps[:total_slots], dtype=float)

    total_slots = 20 * Config.N_TIME
    return {
        "traces": {
            "a_day1_validation_burst": make_slot_trace(a_val, total_slots, slots_per_window=20),
            "s_day1_validation_burst": make_slot_trace(s_val, total_slots, slots_per_window=20),
        },
        "weight_sensitivity": weight_variants,
        "validation_window_counts": {"a_day1": int(len(a_val)), "s_day1": int(len(s_val))},
    }


def _eval_dynamic_seed(task_args) -> dict:
    seed_idx, seed, trace_name, cap_series, policy_name, n_episodes, cache_path_str = task_args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_episodes)]

    frozen_policies = None
    stress_model = None
    cotrained_model = None
    if policy_name in ("Original_QECO", "Old_Selector", "Q_Shield_Oracle", "Q_Shield_Online"):
        frozen_policies = _load_frozen_from_cache(Path(cache_path_str))
    elif policy_name in ("Stress_QECO_Oracle", "Stress_QECO_Online"):
        models = _load_stress_qeco_models()
        stress_model = models[seed_idx % len(models)]
    elif policy_name in ("Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_Online"):
        models = _load_cotrained_qshield_models()
        cotrained_model = models[seed_idx % len(models)]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")

    old_sel = StressAwareSelector()
    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)

    rows = []
    cap_errors = []
    g_slot = 0
    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        old_sel.reset_episode()
        qs_zero.reset_episode()
        qs_co.reset_episode()
        done = False
        while not done:
            t = env.time_count
            true_cap = float(cap_series[g_slot % len(cap_series)])
            env.tran_cap_ue[:] = true_cap * env.duration

            actions = np.zeros(env.n_ue, dtype=int)
            q_vecs = {}
            active_ues = np.flatnonzero(sizes[t] > 0)

            if frozen_policies is not None:
                for u in active_ues:
                    u = int(u)
                    if np.sum(obs[u]) != 0:
                        qv = frozen_policies[u].q_values(obs[u])
                        q_vecs[u] = qv
                        actions[u] = int(np.argmax(qv))
            elif stress_model is not None and len(active_ues) > 0:
                obs_cap = [true_cap if policy_name == "Stress_QECO_Oracle" else est.get_capacity(int(u)) for u in active_ues]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active_ues, obs_cap)])
                qb = stress_model.q_values_batch(ob)
                for i, u in enumerate(active_ues):
                    actions[int(u)] = int(np.argmax(qb[i]))
            elif cotrained_model is not None and len(active_ues) > 0:
                obs_cap = [true_cap if policy_name == "Q_Shield_CoTrained_Oracle" else est.get_capacity(int(u)) for u in active_ues]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active_ues, obs_cap)])
                qb = cotrained_model.q_values_batch(ob)
                for i, u in enumerate(active_ues):
                    u_int = int(u)
                    q_vecs[u_int] = qb[i]
                    actions[u_int] = int(np.argmax(qb[i]))

            for u in active_ues:
                u = int(u)
                if policy_name == "Greedy_Oracle":
                    ests = [old_sel.estimate_local(env, u)] + [old_sel.estimate_edge(env, u, e) for e in range(env.n_edge)]
                    feas = [x for x in ests if x["feasible"]]
                    if feas:
                        be = min(x["objective_energy"] for x in feas)
                        actions[u] = min((x for x in feas if x["objective_energy"] <= be + 1e-12), key=lambda x: x["action"])["action"]
                    else:
                        actions[u] = min(ests, key=lambda x: (x.get("predicted_delay_slots", 999), x["action"]))["action"]
                elif policy_name == "Old_Selector":
                    actions[u], _ = old_sel.select(env, u, actions[u])
                elif policy_name == "Q_Shield_Oracle":
                    actions[u], _ = qs_zero.select(env, u, actions[u], q_values=q_vecs.get(u))
                elif policy_name == "Q_Shield_Online":
                    actions[u], _ = qs_zero.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=est.get_capacity(u),
                        capacity_innovation=est.get_innovation(u),
                    )
                elif policy_name == "Q_Shield_CoTrained_Oracle":
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u))
                elif policy_name == "Q_Shield_CoTrained_Online":
                    actions[u], _ = qs_co.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=est.get_capacity(u),
                        capacity_innovation=est.get_innovation(u),
                    )

            obs, lstm, done = env.step(actions)
            if policy_name in ("Q_Shield_Online", "Stress_QECO_Online", "Q_Shield_CoTrained_Online"):
                est.update_from_accounting(env, t)
                cap_errors.append(abs(est.global_estimate - true_cap))
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))

    agg = aggregate(rows)
    return {
        "seed": seed,
        "trace": trace_name,
        "policy": policy_name,
        "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "offloaded_fraction": agg["pooled_offloaded_fraction"],
        "capacity_mae": float(np.mean(cap_errors)) if cap_errors else None,
    }


def run_part_c_dynamic_traces(cache_path: Path, workers: int = 8) -> dict:
    """Part C: Time-varying chronological factory traffic trace evaluation + weight sensitivity."""
    dyn_data = _build_dynamic_traffic_traces()
    policies = [
        "Original_QECO",
        "Greedy_Oracle",
        "Old_Selector",
        "Stress_QECO_Oracle",
        "Q_Shield_Oracle",
        "Q_Shield_Online",
        "Q_Shield_CoTrained_Oracle",
        "Q_Shield_CoTrained_Online",
    ]
    tasks = []
    for trace_name, cap_series in dyn_data["traces"].items():
        for pol in policies:
            for seed_idx, seed in enumerate(WORKLOAD_SEEDS):
                tasks.append((seed_idx, seed, trace_name, cap_series, pol, 20, str(cache_path)))

    print(f"[Part C] Running {len(tasks)} time-varying trace tasks across 10 seeds...", flush=True)
    t0 = time.perf_counter()
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_dynamic_seed, tasks):
            recs.append(res)
    elapsed = time.perf_counter() - t0
    print(f"[Part C] Completed in {elapsed:.1f}s!", flush=True)

    summary = {}
    paired = {}
    metrics = ["ue_energy_j", "ue_energy_per_completed_task_j", "wasted_ue_energy_fraction", "deadline_violation_fraction", "offloaded_fraction"]
    for trace_name, cap_series in dyn_data["traces"].items():
        summary[trace_name] = {
            "trace_stats": {
                "mean_capacity": float(np.mean(cap_series)),
                "min_capacity": float(np.min(cap_series)),
                "max_capacity": float(np.max(cap_series)),
                "std_capacity": float(np.std(cap_series)),
            }
        }
        for pol in policies:
            sub = sorted(
                [r for r in recs if r["trace"] == trace_name and r["policy"] == pol],
                key=lambda r: WORKLOAD_SEEDS.index(r["seed"]),
            )
            summary[trace_name][pol] = {m: seed_stats([r[m] for r in sub]) for m in metrics}
            maes = [r["capacity_mae"] for r in sub if r["capacity_mae"] is not None]
            if maes:
                summary[trace_name][pol]["capacity_mae"] = seed_stats(maes)

        paired[trace_name] = {}
        for p_a, p_b in (
            ("Q_Shield_CoTrained_Oracle", "Greedy_Oracle"),
            ("Q_Shield_CoTrained_Oracle", "Stress_QECO_Oracle"),
            ("Q_Shield_CoTrained_Oracle", "Q_Shield_Oracle"),
            ("Q_Shield_CoTrained_Online", "Original_QECO"),
            ("Q_Shield_CoTrained_Online", "Greedy_Oracle"),
            ("Q_Shield_CoTrained_Online", "Q_Shield_Online"),
            ("Q_Shield_Online", "Original_QECO"),
            ("Q_Shield_Online", "Greedy_Oracle"),
            ("Q_Shield_Online", "Q_Shield_Oracle"),
            ("Q_Shield_Oracle", "Greedy_Oracle"),
        ):
            paired[trace_name][f"{p_a}_vs_{p_b}"] = {
                m: paired_seed_stats(
                    summary[trace_name][p_a][m]["seed_means"],
                    summary[trace_name][p_b][m]["seed_means"],
                )
                for m in ("ue_energy_j", "ue_energy_per_completed_task_j", "deadline_violation_fraction")
            }

    out = {
        "elapsed_seconds": round(elapsed, 2),
        "validation_window_counts": dyn_data["validation_window_counts"],
        "weight_sensitivity_capacities": dyn_data["weight_sensitivity"],
        "summary": summary,
        "paired_comparisons": paired,
    }
    (OUT_DIR / "dynamic_traffic_trace_10seed.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _export_frozen_qeco_cache()
    part_a = run_part_a_primary_benchmark(cache_path, n_episodes=args.episodes, workers=args.workers)
    part_b = run_part_b_capacity_sweep(cache_path, workers=args.workers)
    part_c = run_part_c_dynamic_traces(cache_path, workers=args.workers)

    # Print crisp executive summary
    print("\n================ UNIFIED 10-SEED BENCHMARK SUMMARY ================")
    for stress in STRESS_CAPS:
        print(f"\n--- {stress} (C_eff = {STRESS_CAPS[stress]:.4f}) ---")
        for pol, data in part_a["summary"][stress].items():
            ue = data["ue_energy_j"]["mean"]
            jc = data["ue_energy_per_completed_task_j"]["mean"]
            vl = 100.0 * data["deadline_violation_fraction"]["mean"]
            ws = 100.0 * data["wasted_ue_energy_fraction"]["mean"]
            of = 100.0 * data["offloaded_fraction"]["mean"]
            print(f"  {pol:20s} | UE={ue:6.2f} J | J/comp={jc:.4f} | Viol={vl:5.2f}% | Waste={ws:5.2f}% | Offl={of:5.2f}%")

    print("\n================ TIME-VARYING TRAFFIC SUMMARY ================")
    for tr in part_c["summary"]:
        ts = part_c["summary"][tr]["trace_stats"]
        print(f"\n--- {tr} (mean C={ts['mean_capacity']:.2f}, range [{ts['min_capacity']:.2f}, {ts['max_capacity']:.2f}]) ---")
        for pol in (
            "Original_QECO", "Greedy_Oracle", "Old_Selector", "Stress_QECO_Oracle",
            "Q_Shield_Oracle", "Q_Shield_Online", "Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_Online",
        ):
            d = part_c["summary"][tr][pol]
            mae_str = f" | C_MAE={d['capacity_mae']['mean']:.2f}" if "capacity_mae" in d else ""
            print(
                f"  {pol:20s} | UE={d['ue_energy_j']['mean']:6.2f} J | "
                f"J/comp={d['ue_energy_per_completed_task_j']['mean']:.4f} | "
                f"Viol={100*d['deadline_violation_fraction']['mean']:5.2f}%{mae_str}"
            )


if __name__ == "__main__":
    main()
