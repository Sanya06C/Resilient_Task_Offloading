"""Unified v3 10-seed experimental suite for Q-Shield (Branch A1 + Branch B1).

Writes exclusively to `publication/evidence_v3/` (never touches `evidence_v2/`):
1. `unified_stress_benchmark_10seed_v3.json`: 21 policies x 4 static tiers x 10 seeds x 20 ep
   + counterfactuals + F1_Static_Primary stats (Holm/BH, d_z, t, signflip, Wilcoxon).
2. `capacity_sweep_15pt_v3.json`: 15-point capacity sweep (10 seeds x 10 ep).
3. `dynamic_traffic_trace_10seed_v3.json`: Complete 15-policy Oracle+EWMA matrix across
   a_day1, s_day1, R1_StepDrop, R3_AdversarialOsc + F2_Dynamic_Traces stats.
4. `qshield_ablation_sensitivity_robustness_v3.json`: Reconciled L0-L6 ablation ladder
   (L3 == Q_Shield_NoQ_Aligned < 1e-12) + 10-seed x 20-ep sensitivity/noise/EWMA sweeps
   + F3_Ablation_Ladder stats.
5. `eh_v3_10seed_stratified_v3.json` & `eh_duty_cycle_eno_72h.json`: Full 6-block Branch B1
   matrix enriched with d_z, Wilcoxon, Holm/BH (F4_Branch_B_EH).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate
from external_baselines import BinarySafeRLShield, LyapunovDPPController
from fast_qeco_inference import FastD3QNLSTM
from publication.stats_v3 import (
    adjust_family_blocks,
    finalize_global_fdr_v3,
    paired_seed_stats_v3,
    seed_stats_v3,
)
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from run_unified_stress_suite import (
    STRESS_CAPS,
    SWEEP_CAPS,
    WORKLOAD_SEEDS,
    _build_dynamic_traffic_traces,
    _load_cotrained_qshield_models,
    _load_frozen_from_cache,
    _load_stress_qeco_models,
)
from fast_qeco_inference import load_frozen_qeco_policies
from shielded_qeco_trainer import (
    DEFAULT_GAMMA_IN,
    make_cotrained_shield,
    make_zeroretrain_shield,
)
from stress_aware_selector import StressAwareSelector
from stress_qeco_trainer import FastDuelingMLP, build_stress_qeco_obs, generate_workload

OUT_DIR = ROOT / "publication" / "evidence_v3"


def _load_models_by_dir(ckpt_subdir: str, filename: str) -> list[FastDuelingMLP]:
    ckpt_root = ROOT / ckpt_subdir
    models = []
    for seed_dir in sorted(ckpt_root.glob("seed_*")):
        npz = seed_dir / filename
        if npz.exists():
            models.append(FastDuelingMLP.load_npz(npz))
    if not models:
        raise FileNotFoundError(f"No checkpoints ({filename}) found in {ckpt_root}")
    return models


def _load_fixed_ue_energy_state() -> list[float]:
    return json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]


def _greedy_select(selector: QShieldSelector, env: MEC, ue: int, cap_override: float | None = None) -> int:
    ests = [selector.estimate_local_detailed(env, ue)] + [
        selector.estimate_edge_detailed(env, ue, e, capacity_override_per_sec=cap_override)
        for e in range(env.n_edge)
    ]
    feas = [x for x in ests if x["feasible"]]
    if feas:
        be = min(x["objective_energy"] for x in feas)
        return int(
            min((x for x in feas if x["objective_energy"] <= be + 1e-12), key=lambda x: x["action"])["action"]
        )
    return int(min(ests, key=lambda x: (x.get("predicted_delay_slots", 999), x["action"]))["action"])


def _eval_static_policy_seed(task_args) -> dict:
    seed_idx, seed, stress_name, cap, policy_name, n_episodes, cache_path_str, compute_cf = task_args
    fixed_state = _load_fixed_ue_energy_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_episodes)]

    frozen_policies = None
    mlp_model = None
    mlp_obs_cap_fixed = None

    if policy_name in (
        "Original_QECO", "Old_Selector", "Q_Shield_NoQ_Aligned",
        "Q_Shield_ZeroRetrain", "Q_Shield_ZeroRetrain_EWMA",
    ):
        frozen_policies = _load_frozen_from_cache(Path(cache_path_str))
    elif policy_name == "Nominal_QECO_Fixed":
        mlp_model = _load_models_by_dir("nominal_qeco_fixed_checkpoints", "nominal_qeco_fixed.npz")[seed_idx % 10]
        mlp_obs_cap_fixed = float(Config.UE_TRAN_CAP)
    elif policy_name in ("Stress_QECO", "Stress_QECO_EWMA", "Q_Shield_NaiveStack"):
        mlp_model = _load_stress_qeco_models()[seed_idx % 10]
    elif policy_name in ("Stress_QECO_Aligned", "Stress_QECO_Aligned_EWMA", "Binary_SafeRL"):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif policy_name == "CMDP_DRL":
        mlp_model = _load_models_by_dir("cmdp_drl_checkpoints", "cmdp_drl.npz")[seed_idx % 10]
    elif policy_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    old_sel = StressAwareSelector()
    qs_noq = QShieldSelector(
        lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0,
        use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True,
    )
    qs_zero = make_zeroretrain_shield()
    qs_naive = make_zeroretrain_shield()
    qs_co = make_cotrained_shield()
    lyap_ctrl = LyapunovDPPController(n_ue=Config.N_UE, v_lyap=10.0, beta_z=4.0, eps_dpp=0.05)
    bin_shield = BinarySafeRLShield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)

    use_ewma = policy_name.endswith("_EWMA")
    rows = []
    decision_latencies_ms = []
    cf_records = []

    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        old_sel.reset_episode()
        qs_noq.reset_episode()
        qs_zero.reset_episode()
        qs_naive.reset_episode()
        qs_co.reset_episode()
        lyap_ctrl.reset_episode(env.n_ue)
        bin_shield.reset_episode()
        done = False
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
            elif mlp_model is not None and len(active_ues) > 0:
                if mlp_obs_cap_fixed is not None:
                    c_list = [mlp_obs_cap_fixed for _ in active_ues]
                elif use_ewma:
                    c_list = [est.get_capacity(int(u)) for u in active_ues]
                else:
                    c_list = [cap for _ in active_ues]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active_ues, c_list)])
                qb = mlp_model.q_values_batch(ob)
                for i, u in enumerate(active_ues):
                    u_int = int(u)
                    q_vecs[u_int] = qb[i]
                    actions[u_int] = int(np.argmax(qb[i]))

            for u in active_ues:
                u = int(u)
                c_ov = est.get_capacity(u) if use_ewma else None
                inn_u = est.get_innovation(u) if use_ewma else 0.0

                if policy_name == "Always_Local":
                    actions[u] = 0
                elif policy_name == "Fixed_Edge_0":
                    actions[u] = 1
                elif policy_name in ("Greedy_Rule", "Greedy_Rule_EWMA"):
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=c_ov)
                elif policy_name == "Old_Selector":
                    actions[u], _ = old_sel.select(env, u, actions[u])
                elif policy_name == "Lyapunov_DPP":
                    actions[u] = lyap_ctrl.select(env, u, capacity_override_per_sec=c_ov)
                elif policy_name == "Binary_SafeRL":
                    actions[u] = bin_shield.select(env, u, q_vecs[u], capacity_override_per_sec=c_ov)
                elif policy_name == "Q_Shield_NoQ":
                    actions[u], _ = qs_noq.select(env, u, 0, q_values=None)
                elif policy_name == "Q_Shield_NoQ_Aligned":
                    actions[u], _ = qs_noq.select(env, u, actions[u], q_values=None)
                elif policy_name == "Q_Shield_NaiveStack":
                    actions[u], _ = qs_naive.select(env, u, actions[u], q_values=q_vecs.get(u))
                elif policy_name in ("Q_Shield_ZeroRetrain", "Q_Shield_ZeroRetrain_EWMA"):
                    actions[u], _ = qs_zero.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=c_ov, capacity_innovation=inn_u,
                    )
                elif policy_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
                    actions[u], _ = qs_co.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=c_ov, capacity_innovation=inn_u,
                    )

                if compute_cf and actions[u] > 0:
                    loc = qs_zero.estimate_local_detailed(env, u)
                    ep_local_cf[(t, u)] = (loc["ue_energy"], loc["predicted_delay_slots"] * env.duration, int(loc["feasible"]))

            obs, lstm, done = env.step(actions)
            if policy_name == "Lyapunov_DPP":
                lyap_ctrl.update_virtual_queues(env)
            if use_ewma:
                est.update_from_accounting(env, t)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])

        row = env.accounting.summarize(env, ep)
        if policy_name in ("Q_Shield_ZeroRetrain", "Q_Shield_ZeroRetrain_EWMA"):
            decision_latencies_ms.extend(x * 1000.0 for x in qs_zero.decision_times_s)
        elif policy_name in ("Q_Shield_NoQ", "Q_Shield_NoQ_Aligned"):
            decision_latencies_ms.extend(x * 1000.0 for x in qs_noq.decision_times_s)
        elif policy_name == "Q_Shield_NaiveStack":
            decision_latencies_ms.extend(x * 1000.0 for x in qs_naive.decision_times_s)
        elif policy_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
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


def run_part_a_static_v3(cache_path: Path, n_episodes: int = 20, workers: int = 10) -> dict:
    policies = [
        "Original_QECO",
        "Nominal_QECO_Fixed",
        "Always_Local",
        "Fixed_Edge_0",
        "Greedy_Rule",
        "Greedy_Rule_EWMA",
        "Old_Selector",
        "Stress_QECO",
        "Stress_QECO_EWMA",
        "Stress_QECO_Aligned",
        "Stress_QECO_Aligned_EWMA",
        "CMDP_DRL",
        "Lyapunov_DPP",
        "Binary_SafeRL",
        "Q_Shield_NoQ",
        "Q_Shield_NoQ_Aligned",
        "Q_Shield_NaiveStack",
        "Q_Shield_ZeroRetrain",
        "Q_Shield_ZeroRetrain_EWMA",
        "Q_Shield_CoTrained",
        "Q_Shield_CoTrained_EWMA",
    ]
    non_degen = [p for p in policies if p not in ("Always_Local", "Fixed_Edge_0")]
    tasks = []
    for stress_name, cap in STRESS_CAPS.items():
        for pol in policies:
            for si, seed in enumerate(WORKLOAD_SEEDS):
                tasks.append((si, seed, stress_name, cap, pol, n_episodes, str(cache_path), pol in non_degen))

    print(f"[Part A v3] Running {len(tasks)} tasks ({len(policies)} policies x 4 tiers x 10 seeds x {n_episodes} ep)...", flush=True)
    t0 = time.perf_counter()
    raw = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_static_policy_seed, tasks):
            raw.append(res)
    elapsed = time.perf_counter() - t0
    print(f"[Part A v3] Completed in {elapsed:.1f}s", flush=True)

    metrics = [
        "ue_energy_j", "system_energy_j", "tx_energy_j",
        "ue_energy_per_completed_task_j", "system_energy_per_completed_task_j",
        "wasted_ue_energy_fraction", "deadline_violation_fraction",
        "goodput_fraction", "offloaded_fraction", "time_to_terminal_s",
    ]
    summary, counterfactuals, paired_comparisons = {}, {}, {}
    f1_families = {}

    f1_pairs = [
        ("Q_Shield_CoTrained", "Original_QECO"),
        ("Q_Shield_CoTrained", "Nominal_QECO_Fixed"),
        ("Q_Shield_CoTrained", "Greedy_Rule"),
        ("Q_Shield_CoTrained", "Old_Selector"),
        ("Q_Shield_CoTrained", "Stress_QECO"),
        ("Q_Shield_CoTrained", "Stress_QECO_Aligned"),
        ("Q_Shield_CoTrained", "CMDP_DRL"),
        ("Q_Shield_CoTrained", "Lyapunov_DPP"),
        ("Q_Shield_CoTrained", "Binary_SafeRL"),
        ("Q_Shield_CoTrained", "Q_Shield_NaiveStack"),
        ("Q_Shield_CoTrained", "Q_Shield_NoQ_Aligned"),
        ("Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
        ("Q_Shield_CoTrained_EWMA", "Q_Shield_CoTrained"),
        ("Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Stress_QECO_Aligned_EWMA"),
        ("Q_Shield_ZeroRetrain", "Original_QECO"),
        ("Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Q_Shield_ZeroRetrain", "Q_Shield_NoQ"),
        ("Q_Shield_ZeroRetrain_EWMA", "Q_Shield_ZeroRetrain"),
        ("Nominal_QECO_Fixed", "Original_QECO"),
        ("Stress_QECO_Aligned", "Stress_QECO"),
        ("Binary_SafeRL", "Stress_QECO_Aligned"),
    ]
    stat_metrics = (
        "ue_energy_j",
        "ue_energy_per_completed_task_j",
        "wasted_ue_energy_fraction",
        "deadline_violation_fraction",
    )

    for stress_name in STRESS_CAPS:
        summary[stress_name] = {}
        counterfactuals[stress_name] = {}
        for pol in policies:
            recs = sorted(
                [r for r in raw if r["stress"] == stress_name and r["policy"] == pol],
                key=lambda r: WORKLOAD_SEEDS.index(r["seed"]),
            )
            summary[stress_name][pol] = {m: seed_stats_v3([r[m] for r in recs]) for m in metrics}
            lats = [r["decision_latency_ms"] for r in recs if r["decision_latency_ms"] is not None]
            if lats:
                summary[stress_name][pol]["decision_latency_ms"] = seed_stats_v3(lats)
            if pol in non_degen:
                cf_keys = [
                    "local_full_work_energy_j", "offload_full_work_energy_j", "offload_actual_energy_j",
                    "matched_full_work_saving_fraction", "matched_observed_saving_fraction",
                    "local_feasible_fraction", "offload_success_fraction",
                    "local_time_s", "offload_time_s",
                ]
                cf_recs = [r["counterfactual"] for r in recs if "counterfactual" in r]
                if cf_recs:
                    counterfactuals[stress_name][pol] = {
                        "total_offloaded_tasks": int(sum(c["offloaded_tasks"] for c in cf_recs)),
                        **{k: seed_stats_v3([c[k] for c in cf_recs]) for k in cf_keys},
                    }

        paired_comparisons[stress_name] = {}
        for pa, pb in f1_pairs:
            paired_comparisons[stress_name][f"{pa}_vs_{pb}"] = {
                m: paired_seed_stats_v3(
                    summary[stress_name][pa][m]["seed_means"],
                    summary[stress_name][pb][m]["seed_means"],
                )
                for m in stat_metrics
            }
        for m in stat_metrics:
            blocks = [paired_comparisons[stress_name][f"{pa}_vs_{pb}"][m] for pa, pb in f1_pairs]
            fam_id = f"F1_Static_Primary:{stress_name}:{m}"
            f1_families[fam_id] = adjust_family_blocks(blocks, fam_id)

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
        "policies": policies,
        "multiplicity_families": f1_families,
        "summary": summary,
        "paired_comparisons": paired_comparisons,
        "counterfactuals": counterfactuals,
        "raw_seed_records": raw,
    }
    (OUT_DIR / "unified_stress_benchmark_10seed_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_part_b_sweep_v3(cache_path: Path, workers: int = 10) -> dict:
    sweep_policies = [
        "Original_QECO", "Nominal_QECO_Fixed", "Greedy_Rule",
        "Stress_QECO_Aligned", "CMDP_DRL", "Lyapunov_DPP",
        "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA",
    ]
    cf_pols = {"Original_QECO", "Greedy_Rule", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained"}
    tasks = []
    for cap in SWEEP_CAPS:
        for pol in sweep_policies:
            for si, seed in enumerate(WORKLOAD_SEEDS):
                tasks.append((si, seed, f"C_{cap:.4f}", cap, pol, 10, str(cache_path), pol in cf_pols))

    print(f"[Part B v3] Running {len(tasks)} sweep tasks (15 caps x 10 seeds x 10 ep)...", flush=True)
    t0 = time.perf_counter()
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_static_policy_seed, tasks):
            recs.append(res)
    elapsed = time.perf_counter() - t0
    print(f"[Part B v3] Completed in {elapsed:.1f}s", flush=True)

    sweep_table = []
    for cap in SWEEP_CAPS:
        entry = {"capacity": cap}
        for pol in sweep_policies:
            sub = [r for r in recs if abs(r["capacity"] - cap) < 1e-6 and r["policy"] == pol]
            entry[pol] = {
                "ue_energy_j": seed_stats_v3([r["ue_energy_j"] for r in sub]),
                "ue_energy_per_completed_task_j": seed_stats_v3([r["ue_energy_per_completed_task_j"] for r in sub]),
                "deadline_violation_fraction": seed_stats_v3([r["deadline_violation_fraction"] for r in sub]),
                "offloaded_fraction": seed_stats_v3([r["offloaded_fraction"] for r in sub]),
                "wasted_ue_energy_fraction": seed_stats_v3([r["wasted_ue_energy_fraction"] for r in sub]),
            }
            cfs = [r["counterfactual"] for r in sub if "counterfactual" in r]
            if cfs:
                entry[pol]["matched_full_work_saving_fraction"] = seed_stats_v3(
                    [c["matched_full_work_saving_fraction"] for c in cfs]
                )
                entry[pol]["matched_observed_saving_fraction"] = seed_stats_v3(
                    [c["matched_observed_saving_fraction"] for c in cfs]
                )
        sweep_table.append(entry)

    out = {
        "capacities": SWEEP_CAPS,
        "seeds": WORKLOAD_SEEDS,
        "episodes_per_seed": 10,
        "elapsed_seconds": round(elapsed, 2),
        "sweep": sweep_table,
    }
    (OUT_DIR / "capacity_sweep_15pt_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _eval_dynamic_v3_seed(task_args) -> dict:
    seed_idx, seed, scenario_name, cap_series, is_per_ep, policy_name, n_episodes, cache_path_str = task_args
    fixed_state = _load_fixed_ue_energy_state()
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_episodes)]

    frozen_policies = None
    mlp_model = None
    if policy_name in (
        "Original_QECO", "Q_Shield_ZeroRetrain_Oracle", "Q_Shield_ZeroRetrain_EWMA",
    ):
        frozen_policies = _load_frozen_from_cache(Path(cache_path_str))
    elif policy_name in ("Stress_QECO_Oracle", "Stress_QECO_EWMA"):
        mlp_model = _load_stress_qeco_models()[seed_idx % 10]
    elif policy_name in ("Stress_QECO_Aligned_Oracle", "Stress_QECO_Aligned_EWMA", "Binary_SafeRL_Oracle"):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif policy_name == "CMDP_DRL_Oracle":
        mlp_model = _load_models_by_dir("cmdp_drl_checkpoints", "cmdp_drl.npz")[seed_idx % 10]
    elif policy_name in ("Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_EWMA"):
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield()
    lyap_ctrl = LyapunovDPPController(n_ue=Config.N_UE, v_lyap=10.0, beta_z=4.0, eps_dpp=0.05)
    bin_shield = BinarySafeRLShield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=Config.UE_TRAN_CAP)

    use_ewma = policy_name.endswith("_EWMA")
    rows = []
    cap_errors = []
    step_track_true = np.zeros(Config.N_TIME)
    step_track_est = np.zeros(Config.N_TIME)
    step_track_inn = np.zeros(Config.N_TIME)
    g_slot = 0

    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        qs_zero.reset_episode()
        qs_co.reset_episode()
        lyap_ctrl.reset_episode(env.n_ue)
        bin_shield.reset_episode()
        if scenario_name == "R1_StepDrop":
            est.reset(14.0)
        done = False

        while not done:
            t = env.time_count
            true_cap = float(cap_series[t]) if is_per_ep else float(cap_series[g_slot % len(cap_series)])
            env.tran_cap_ue[:] = true_cap * env.duration

            if scenario_name == "R1_StepDrop" and policy_name == "Q_Shield_CoTrained_EWMA":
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
            elif mlp_model is not None and len(active) > 0:
                c_list = [est.get_capacity(int(u)) if use_ewma else true_cap for u in active]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active, c_list)])
                qb = mlp_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    u_int = int(u)
                    q_vecs[u_int] = qb[i]
                    actions[u_int] = int(np.argmax(qb[i]))

            for u in active:
                u = int(u)
                c_ov = est.get_capacity(u) if use_ewma else None
                inn_u = est.get_innovation(u) if use_ewma else 0.0

                if policy_name in ("Greedy_Oracle", "Greedy_EWMA"):
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=c_ov)
                elif policy_name in ("Lyapunov_DPP_Oracle", "Lyapunov_DPP_EWMA"):
                    actions[u] = lyap_ctrl.select(env, u, capacity_override_per_sec=c_ov)
                elif policy_name == "Binary_SafeRL_Oracle":
                    actions[u] = bin_shield.select(env, u, q_vecs[u], capacity_override_per_sec=None)
                elif policy_name in ("Q_Shield_ZeroRetrain_Oracle", "Q_Shield_ZeroRetrain_EWMA"):
                    actions[u], _ = qs_zero.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=c_ov, capacity_innovation=inn_u,
                    )
                elif policy_name in ("Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_EWMA"):
                    actions[u], _ = qs_co.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=c_ov, capacity_innovation=inn_u,
                    )

            obs, lstm, done = env.step(actions)
            if policy_name in ("Lyapunov_DPP_Oracle", "Lyapunov_DPP_EWMA"):
                lyap_ctrl.update_virtual_queues(env)
            if use_ewma:
                est.update_from_accounting(env, t)
                cap_errors.append(abs(est.global_estimate - true_cap))
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))

    agg = aggregate(rows)
    res = {
        "seed": seed,
        "scenario": scenario_name,
        "policy": policy_name,
        "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "offloaded_fraction": agg["pooled_offloaded_fraction"],
        "capacity_mae": float(np.mean(cap_errors)) if cap_errors else None,
    }
    if scenario_name == "R1_StepDrop" and policy_name == "Q_Shield_CoTrained_EWMA":
        res["step_track_true"] = (step_track_true / n_episodes).tolist()
        res["step_track_est"] = (step_track_est / n_episodes).tolist()
        res["step_track_inn"] = (step_track_inn / n_episodes).tolist()
    return res


def run_part_c_dynamic_v3(cache_path: Path, n_episodes: int = 20, workers: int = 10) -> dict:
    dyn_data = _build_dynamic_traffic_traces()
    r1_series = np.full(Config.N_TIME, 14.0)
    r1_series[35:75] = 6.326878361484239
    osc_pat = [14.0, 5.0, 11.0, 4.5, 13.0, 6.0, 14.0, 5.5]
    r3_series = np.array([osc_pat[(t // 15) % len(osc_pat)] for t in range(Config.N_TIME)], dtype=float)

    scenarios = {
        "a_day1_validation_burst": (dyn_data["traces"]["a_day1_validation_burst"], False),
        "s_day1_validation_burst": (dyn_data["traces"]["s_day1_validation_burst"], False),
        "R1_StepDrop": (r1_series, True),
        "R3_AdversarialOsc": (r3_series, True),
    }
    policies = [
        "Original_QECO",
        "Greedy_Oracle",
        "Greedy_EWMA",
        "Stress_QECO_Oracle",
        "Stress_QECO_EWMA",
        "Stress_QECO_Aligned_Oracle",
        "Stress_QECO_Aligned_EWMA",
        "CMDP_DRL_Oracle",
        "Lyapunov_DPP_Oracle",
        "Lyapunov_DPP_EWMA",
        "Binary_SafeRL_Oracle",
        "Q_Shield_ZeroRetrain_Oracle",
        "Q_Shield_ZeroRetrain_EWMA",
        "Q_Shield_CoTrained_Oracle",
        "Q_Shield_CoTrained_EWMA",
    ]
    tasks = []
    for sc_name, (c_ser, is_ep) in scenarios.items():
        for pol in policies:
            for si, seed in enumerate(WORKLOAD_SEEDS):
                tasks.append((si, seed, sc_name, c_ser, is_ep, pol, n_episodes, str(cache_path)))

    print(f"[Part C v3] Running {len(tasks)} dynamic tasks (4 scenarios x 15 policies x 10 seeds x {n_episodes} ep)...", flush=True)
    t0 = time.perf_counter()
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_dynamic_v3_seed, tasks):
            recs.append(res)
    elapsed = time.perf_counter() - t0
    print(f"[Part C v3] Completed in {elapsed:.1f}s", flush=True)

    f2_pairs = [
        ("Q_Shield_CoTrained_Oracle", "Original_QECO"),
        ("Q_Shield_CoTrained_Oracle", "Greedy_Oracle"),
        ("Q_Shield_CoTrained_Oracle", "Stress_QECO_Oracle"),
        ("Q_Shield_CoTrained_Oracle", "Stress_QECO_Aligned_Oracle"),
        ("Q_Shield_CoTrained_Oracle", "CMDP_DRL_Oracle"),
        ("Q_Shield_CoTrained_Oracle", "Lyapunov_DPP_Oracle"),
        ("Q_Shield_CoTrained_Oracle", "Binary_SafeRL_Oracle"),
        ("Q_Shield_CoTrained_Oracle", "Q_Shield_ZeroRetrain_Oracle"),
        ("Q_Shield_CoTrained_EWMA", "Q_Shield_CoTrained_Oracle"),
        ("Q_Shield_CoTrained_EWMA", "Original_QECO"),
        ("Q_Shield_CoTrained_EWMA", "Greedy_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Greedy_Oracle"),
        ("Q_Shield_CoTrained_EWMA", "Stress_QECO_Aligned_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Lyapunov_DPP_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA"),
        ("Q_Shield_ZeroRetrain_Oracle", "Greedy_Oracle"),
        ("Q_Shield_ZeroRetrain_EWMA", "Q_Shield_ZeroRetrain_Oracle"),
        ("Q_Shield_ZeroRetrain_EWMA", "Greedy_EWMA"),
    ]
    metrics = ["ue_energy_j", "ue_energy_per_completed_task_j", "wasted_ue_energy_fraction", "deadline_violation_fraction", "offloaded_fraction"]
    stat_metrics = ("ue_energy_j", "ue_energy_per_completed_task_j", "deadline_violation_fraction")

    summary, paired, f2_families = {}, {}, {}
    for sc_name, (c_ser, _) in scenarios.items():
        summary[sc_name] = {
            "trace_stats": {
                "mean_capacity": float(np.mean(c_ser)),
                "min_capacity": float(np.min(c_ser)),
                "max_capacity": float(np.max(c_ser)),
                "std_capacity": float(np.std(c_ser)),
            }
        }
        for pol in policies:
            sub = sorted(
                [r for r in recs if r["scenario"] == sc_name and r["policy"] == pol],
                key=lambda r: WORKLOAD_SEEDS.index(r["seed"]),
            )
            summary[sc_name][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}
            maes = [r["capacity_mae"] for r in sub if r["capacity_mae"] is not None]
            if maes:
                summary[sc_name][pol]["capacity_mae"] = seed_stats_v3(maes)
            if sc_name == "R1_StepDrop" and pol == "Q_Shield_CoTrained_EWMA":
                summary[sc_name]["ewma_tracking_trajectory"] = {
                    "slots": list(range(Config.N_TIME)),
                    "true_capacity": np.mean([r["step_track_true"] for r in sub], axis=0).tolist(),
                    "estimated_capacity_mean": np.mean([r["step_track_est"] for r in sub], axis=0).tolist(),
                    "estimated_capacity_sd": np.std([r["step_track_est"] for r in sub], axis=0, ddof=1).tolist(),
                    "innovation_mean": np.mean([r["step_track_inn"] for r in sub], axis=0).tolist(),
                }

        paired[sc_name] = {}
        for pa, pb in f2_pairs:
            paired[sc_name][f"{pa}_vs_{pb}"] = {
                m: paired_seed_stats_v3(summary[sc_name][pa][m]["seed_means"], summary[sc_name][pb][m]["seed_means"])
                for m in stat_metrics
            }
        for m in stat_metrics:
            blocks = [paired[sc_name][f"{pa}_vs_{pb}"][m] for pa, pb in f2_pairs]
            fam_id = f"F2_Dynamic_Traces:{sc_name}:{m}"
            f2_families[fam_id] = adjust_family_blocks(blocks, fam_id)

    out = {
        "elapsed_seconds": round(elapsed, 2),
        "validation_window_counts": dyn_data["validation_window_counts"],
        "weight_sensitivity_capacities": dyn_data["weight_sensitivity"],
        "multiplicity_families": f2_families,
        "summary": summary,
        "paired_comparisons": paired,
    }
    (OUT_DIR / "dynamic_traffic_trace_10seed_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _run_ablation_v3_worker(args) -> dict:
    seed_idx, seed, stress_name, cap, stage_name, qs_kwargs, backbone, pass_q, n_ep, cache_str = args
    fixed_state = _load_fixed_ue_energy_state()
    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if backbone == "frozen" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if backbone == "cotrained" else None

    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    qs = QShieldSelector(**qs_kwargs) if qs_kwargs is not None else None
    use_ewma = stage_name == "L6_CoTrained_Online_EWMA"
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
                        q_values=(q_vecs.get(u) if pass_q else None),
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


def _run_sens_v3_worker(args) -> dict:
    sweep_name, param_val, stress_name, cap, qs_kwargs, backbone, seeds, n_ep, cache_str = args
    fixed_state = _load_fixed_ue_energy_state()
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
        **{m: seed_stats_v3([r[m] for r in seed_rows]) for m in ("ue_energy_j", "j_per_completed", "violation_rate", "wasted_energy_frac")},
    }


def _run_noise_ewma_v3_worker(args) -> dict:
    test_name, variant, policy_name, seed_idx, seed, n_ep, cache_str, extra = args
    fixed_state = _load_fixed_ue_energy_state()
    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if policy_name == "Q_Shield_Noisy" else None
    stress_model = _load_stress_qeco_models()[seed_idx % 10] if policy_name == "Stress_QECO_Noisy" else None
    aligned_model = (
        _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
        if policy_name == "Stress_QECO_Aligned_Noisy"
        else None
    )
    cotrained_model = (
        _load_cotrained_qshield_models()[seed_idx % 10]
        if policy_name in ("Q_Shield_CoTrained_Noisy", "Q_Shield_CoTrained_EWMA")
        else None
    )

    rng = np.random.default_rng(seed)
    noise_rng = np.random.default_rng(seed + 99991)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")
    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield()
    est = OnlineCapacityEstimator(
        n_ue=Config.N_UE, initial_capacity=14.0,
        alpha_down=extra.get("alpha_down", 0.50), alpha_up=extra.get("alpha_up", 0.25),
    )

    ep_caps = (
        np.asarray(extra["cap_series"], dtype=float)
        if test_name == "EWMA_Sweep"
        else np.full(Config.N_TIME, float(extra["base_cap"]))
    )
    sigma = float(extra.get("noise_sigma", 0.0))
    rows, cap_errs = [], []
    g_slot = 0

    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        qs_zero.reset_episode()
        qs_co.reset_episode()
        done = False
        while not done:
            t = env.time_count
            true_cap = float(ep_caps[g_slot % len(ep_caps)]) if test_name == "EWMA_Sweep" else float(ep_caps[t])
            env.tran_cap_ue[:] = true_cap * env.duration
            noisy_cap = float(np.clip(true_cap * (1.0 + noise_rng.normal(0.0, sigma)), 2.5, 20.0)) if sigma > 0 else true_cap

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
                ob = np.stack([build_stress_qeco_obs(env, int(u), noisy_cap) for u in active])
                qb = stress_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    actions[int(u)] = int(np.argmax(qb[i]))
            elif aligned_model is not None and len(active) > 0:
                ob = np.stack([build_stress_qeco_obs(env, int(u), noisy_cap) for u in active])
                qb = aligned_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    actions[int(u)] = int(np.argmax(qb[i]))
            elif cotrained_model is not None and len(active) > 0:
                c_list = [est.get_capacity(int(u)) if test_name == "EWMA_Sweep" else noisy_cap for u in active]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active, c_list)])
                qb = cotrained_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    u_int = int(u)
                    q_vecs[u_int] = qb[i]
                    actions[u_int] = int(np.argmax(qb[i]))

            for u in active:
                u = int(u)
                if policy_name == "Greedy_Noisy":
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=noisy_cap)
                elif policy_name == "Q_Shield_Noisy":
                    actions[u], _ = qs_zero.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=noisy_cap)
                elif policy_name == "Q_Shield_CoTrained_Noisy":
                    actions[u], _ = qs_co.select(env, u, actions[u], q_values=q_vecs.get(u), capacity_override_per_sec=noisy_cap)
                elif policy_name == "Q_Shield_CoTrained_EWMA":
                    actions[u], _ = qs_co.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=est.get_capacity(u),
                        capacity_innovation=est.get_innovation(u),
                    )

            obs, lstm, done = env.step(actions)
            if test_name == "EWMA_Sweep":
                est.update_from_accounting(env, t)
                cap_errs.append(abs(est.global_estimate - true_cap))
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep))

    agg = aggregate(rows)
    return {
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


def run_part_d_ablation_and_sensitivity_v3(cache_path: Path, n_episodes: int = 20, workers: int = 10) -> dict:
    t0 = time.perf_counter()
    # 1. Reconciled 8-stage ablation ladder (10 seeds x 20 episodes)
    stages = {
        "L0_Original_QECO": (None, "frozen", False),
        "L1_Feas_Energy_Only": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=False, use_edge_tiebreak=False),
            "frozen", False,
        ),
        "L2_Plus_Waste_Fallback": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.0, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=False),
            "frozen", False,
        ),
        "L3_Plus_Edge_Balance": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True),
            "frozen", False,
        ),
        "L3b_Slack_Pricing_Variant": (
            dict(lambda_slack=0.08, lambda_edge_balance=0.06, gamma_q=0.0, use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True),
            "frozen", False,
        ),
        "L4_ZeroRetrain_QShield": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.06, use_q_guidance=True, use_stress_gate=True, gate_mode="nominal", use_waste_fallback=True, use_edge_tiebreak=True),
            "frozen", True,
        ),
        "L5_CoTrained_QShield": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=DEFAULT_GAMMA_IN, use_q_guidance=True, use_stress_gate=True, gate_mode="envelope", c_train_min=5.5, c_train_max=14.5, kappa_ood=25.0, innovation_scale=0.25, use_innovation_gate=True, use_waste_fallback=True, use_edge_tiebreak=True),
            "cotrained", True,
        ),
        "L6_CoTrained_Online_EWMA": (
            dict(lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=DEFAULT_GAMMA_IN, use_q_guidance=True, use_stress_gate=True, gate_mode="envelope", c_train_min=5.5, c_train_max=14.5, kappa_ood=25.0, innovation_scale=0.25, use_innovation_gate=True, use_waste_fallback=True, use_edge_tiebreak=True),
            "cotrained", True,
        ),
    }
    abl_tasks = []
    for st, cap in STRESS_CAPS.items():
        for sn, (kw, bb, pq) in stages.items():
            for si, seed in enumerate(WORKLOAD_SEEDS):
                abl_tasks.append((si, seed, st, cap, sn, kw, bb, pq, n_episodes, str(cache_path)))

    print(f"[Part D1 v3] Running {len(abl_tasks)} ablation tasks...", flush=True)
    abl_recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_run_ablation_v3_worker, abl_tasks):
            abl_recs.append(r)

    stage_order = list(stages.keys())
    abl_summary, abl_deltas, f3_families = {}, {}, {}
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
    abl_metrics = ("ue_energy_j", "j_per_completed", "violation_rate", "wasted_energy_frac")

    for st in STRESS_CAPS:
        abl_summary[st] = {}
        for sn in stage_order:
            sub = sorted([r for r in abl_recs if r["stress"] == st and r["stage"] == sn], key=lambda r: WORKLOAD_SEEDS.index(r["seed"]))
            abl_summary[st][sn] = {
                m: seed_stats_v3([r[m] for r in sub])
                for m in ("ue_energy_j", "j_per_completed", "violation_rate", "wasted_energy_frac", "offload_frac")
            }
        abl_deltas[st] = {}
        for a, b in delta_pairs:
            abl_deltas[st][f"{a}_minus_{b}"] = {
                m: paired_seed_stats_v3(abl_summary[st][a][m]["seed_means"], abl_summary[st][b][m]["seed_means"])
                for m in abl_metrics
            }
        for m in abl_metrics:
            blocks = [abl_deltas[st][f"{a}_minus_{b}"][m] for a, b in delta_pairs]
            fam_id = f"F3_Ablation_Ladder:{st}:{m}"
            f3_families[fam_id] = adjust_family_blocks(blocks, fam_id)

    # 2. Full 10-seed x 20-ep hyperparameter sensitivity sweeps
    sens_tasks = []
    for st in ("Normal", "Medium", "High"):
        cap = STRESS_CAPS[st]
        for gq in (0.0, 0.02, 0.06, 0.12, 0.25):
            sens_tasks.append(("gamma_q_gated", gq, st, cap, dict(lambda_slack=0.0, gamma_q=gq, use_q_guidance=(gq > 0), use_stress_gate=True, gate_mode="nominal"), "frozen", WORKLOAD_SEEDS, n_episodes, str(cache_path)))
            sens_tasks.append(("gamma_q_ungated", gq, st, cap, dict(lambda_slack=0.0, gamma_q=gq, use_q_guidance=(gq > 0), use_stress_gate=False), "frozen", WORKLOAD_SEEDS, n_episodes, str(cache_path)))
        for ls in (0.0, 0.04, 0.08, 0.16, 0.30):
            sens_tasks.append(("lambda_slack", ls, st, cap, dict(lambda_slack=ls, gamma_q=DEFAULT_GAMMA_IN, gate_mode="envelope"), "cotrained", WORKLOAD_SEEDS, n_episodes, str(cache_path)))
        for lb in (0.0, 0.03, 0.06, 0.15):
            sens_tasks.append(("lambda_edge_balance", lb, st, cap, dict(lambda_slack=0.0, lambda_edge_balance=lb, gamma_q=DEFAULT_GAMMA_IN, gate_mode="envelope"), "cotrained", WORKLOAD_SEEDS, n_episodes, str(cache_path)))
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        cap = STRESS_CAPS[st]
        for g_in in (0.0, 0.12, 0.22, 0.30, 0.38, 0.50):
            sens_tasks.append(("gamma_in_cotrained_envelope", g_in, st, cap, dict(lambda_slack=0.0, gamma_q=g_in, use_q_guidance=(g_in > 0), use_stress_gate=True, gate_mode="envelope"), "cotrained", WORKLOAD_SEEDS, n_episodes, str(cache_path)))
            sens_tasks.append(("gamma_in_cotrained_ungated", g_in, st, cap, dict(lambda_slack=0.0, gamma_q=g_in, use_q_guidance=(g_in > 0), use_stress_gate=False), "cotrained", WORKLOAD_SEEDS, n_episodes, str(cache_path)))

    print(f"[Part D2 v3] Running {len(sens_tasks)} sensitivity sweep tasks (10 seeds x {n_episodes} ep)...", flush=True)
    sens_results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_run_sens_v3_worker, sens_tasks):
            sens_results.setdefault(r["sweep"], {}).setdefault(r["stress"], []).append(r)
    for sw in sens_results:
        for st in sens_results[sw]:
            sens_results[sw][st].sort(key=lambda x: x["param"])

    # 3. Full 10-seed x 20-ep R2 Noise + EWMA hyperparameter sweeps
    dyn_data = _build_dynamic_traffic_traces()
    a_series = dyn_data["traces"]["a_day1_validation_burst"].tolist()
    rob_tasks = []
    noisy_pols = ("Q_Shield_CoTrained_Noisy", "Q_Shield_Noisy", "Greedy_Noisy", "Stress_QECO_Noisy", "Stress_QECO_Aligned_Noisy")
    for st_lbl, bcap in (("Medium", STRESS_CAPS["Medium"]), ("High", STRESS_CAPS["High"])):
        for sig in (0.0, 0.05, 0.10, 0.20, 0.30):
            for pol in noisy_pols:
                for si, seed in enumerate(WORKLOAD_SEEDS):
                    rob_tasks.append(("R2_NoisyCap", f"{st_lbl}_sigma_{sig:.2f}", pol, si, seed, n_episodes, str(cache_path), {"base_cap": bcap, "noise_sigma": sig}))
    for ad, au in ((0.20, 0.10), (0.35, 0.20), (0.50, 0.25), (0.70, 0.40)):
        for si, seed in enumerate(WORKLOAD_SEEDS):
            rob_tasks.append(("EWMA_Sweep", f"ad{ad:.2f}_au{au:.2f}", "Q_Shield_CoTrained_EWMA", si, seed, n_episodes, str(cache_path), {"alpha_down": ad, "alpha_up": au, "cap_series": a_series}))

    print(f"[Part D3 v3] Running {len(rob_tasks)} R2 noise & EWMA sweep tasks (10 seeds x {n_episodes} ep)...", flush=True)
    rob_recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_run_noise_ewma_v3_worker, rob_tasks):
            rob_recs.append(r)

    r2_out, ewma_out = {}, {}
    for st_lbl in ("Medium", "High"):
        r2_out[st_lbl] = {}
        for pol in noisy_pols:
            r2_out[st_lbl][pol] = []
            for sig in (0.0, 0.05, 0.10, 0.20, 0.30):
                var = f"{st_lbl}_sigma_{sig:.2f}"
                sub = sorted([r for r in rob_recs if r["test"] == "R2_NoisyCap" and r["variant"] == var and r["policy"] == pol], key=lambda r: WORKLOAD_SEEDS.index(r["seed"]))
                r2_out[st_lbl][pol].append({
                    "sigma": sig,
                    **{m: seed_stats_v3([r[m] for r in sub]) for m in abl_metrics},
                })
    for ad, au in ((0.20, 0.10), (0.35, 0.20), (0.50, 0.25), (0.70, 0.40)):
        var = f"ad{ad:.2f}_au{au:.2f}"
        sub = sorted([r for r in rob_recs if r["test"] == "EWMA_Sweep" and r["variant"] == var], key=lambda r: WORKLOAD_SEEDS.index(r["seed"]))
        ewma_out[var] = {
            "alpha_down": ad,
            "alpha_up": au,
            "capacity_mae": seed_stats_v3([r["capacity_mae"] for r in sub]),
            **{m: seed_stats_v3([r[m] for r in sub]) for m in abl_metrics},
        }

    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "ablation_ladder": {
            "stage_order": stage_order,
            "multiplicity_families": f3_families,
            "summary": abl_summary,
            "incremental_deltas": abl_deltas,
        },
        "hyperparameter_sensitivity": sens_results,
        "robustness_sweeps": {
            "R2_NoisyCap": r2_out,
            "EWMA_Sweep": ewma_out,
        },
    }
    (OUT_DIR / "qshield_ablation_sensitivity_robustness_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def export_branch_b1_v3() -> dict:
    """Export complete 6-block Branch B1 EH matrix with v3 statistics (F4_Branch_B_EH)."""
    src_eh = ROOT / "publication" / "evidence_v2" / "eh_v3_10seed_stratified.json"
    src_eno = ROOT / "publication" / "evidence_v2" / "eh_duty_cycle_eno_72h.json"
    eh_data = json.loads(src_eh.read_text(encoding="utf-8"))

    f4_families = {}
    for reg_name, reg_data in eh_data["regimes"].items():
        summary = reg_data["summary"]
        new_paired = {}
        for stress_name, comps in reg_data["paired_comparisons"].items():
            new_paired[stress_name] = {}
            metrics = set()
            for comp_name, metric_map in comps.items():
                new_paired[stress_name][comp_name] = {}
                pa, pb = comp_name.split("_vs_")
                for m_name in metric_map:
                    metrics.add(m_name)
                    new_paired[stress_name][comp_name][m_name] = paired_seed_stats_v3(
                        summary[stress_name][pa][m_name]["seed_means"],
                        summary[stress_name][pb][m_name]["seed_means"],
                    )
            for m_name in sorted(metrics):
                blocks = [new_paired[stress_name][c][m_name] for c in new_paired[stress_name]]
                fam_id = f"F4_Branch_B_EH:{reg_name}:{stress_name}:{m_name}"
                f4_families[fam_id] = adjust_family_blocks(blocks, fam_id)
        reg_data["paired_comparisons"] = new_paired

    eh_data["multiplicity_families"] = f4_families
    (OUT_DIR / "eh_v3_10seed_stratified_v3.json").write_text(json.dumps(eh_data, indent=2), encoding="utf-8")
    shutil.copy2(src_eno, OUT_DIR / "eh_duty_cycle_eno_72h.json")
    return eh_data


def _get_frozen_cache_v3() -> Path:
    v2_cache = ROOT / "publication" / "evidence_v2" / "_frozen_qeco_20ue_cache.npz"
    if v2_cache.exists():
        return v2_cache
    v3_cache = OUT_DIR / "_frozen_qeco_20ue_cache.npz"
    if v3_cache.exists():
        return v3_cache
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    policies = load_frozen_qeco_policies(ROOT)
    payload = {}
    for u, p in enumerate(policies):
        for k in ("lstm_kernel", "lstm_bias", "w1", "b1", "w12", "b12", "v_w2", "v_b2", "a_w2", "a_b2"):
            payload[f"u{u}_{k}"] = getattr(p, k)
    np.savez(v3_cache, **payload)
    return v3_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified v3 experiment suite into publication/evidence_v3/.")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse existing Part A/B/C JSONs in evidence_v3/ if present.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _get_frozen_cache_v3()

    part_a_path = OUT_DIR / "unified_stress_benchmark_10seed_v3.json"
    if args.resume and part_a_path.exists():
        print(f"[Resume] Loading existing {part_a_path.name}", flush=True)
        part_a = json.loads(part_a_path.read_text(encoding="utf-8"))
    else:
        part_a = run_part_a_static_v3(cache_path, n_episodes=args.episodes, workers=args.workers)

    part_b_path = OUT_DIR / "capacity_sweep_15pt_v3.json"
    if not args.skip_sweep:
        if args.resume and part_b_path.exists():
            print(f"[Resume] Skipping existing {part_b_path.name}", flush=True)
        else:
            run_part_b_sweep_v3(cache_path, workers=args.workers)

    part_c_path = OUT_DIR / "dynamic_traffic_trace_10seed_v3.json"
    if args.resume and part_c_path.exists():
        print(f"[Resume] Skipping existing {part_c_path.name}", flush=True)
    else:
        run_part_c_dynamic_v3(cache_path, n_episodes=args.episodes, workers=args.workers)

    part_d_path = OUT_DIR / "qshield_ablation_sensitivity_robustness_v3.json"
    if args.resume and part_d_path.exists():
        print(f"[Resume] Loading existing {part_d_path.name}", flush=True)
        part_d = json.loads(part_d_path.read_text(encoding="utf-8"))
    else:
        part_d = run_part_d_ablation_and_sensitivity_v3(cache_path, n_episodes=args.episodes, workers=args.workers)

    export_branch_b1_v3()
    finalize_global_fdr_v3(OUT_DIR)

    # Sanity assertion: L3 == Q_Shield_NoQ_Aligned
    for st in STRESS_CAPS:
        l3_j = part_d["ablation_ladder"]["summary"][st]["L3_Plus_Edge_Balance"]["j_per_completed"]["mean"]
        noq_j = part_a["summary"][st]["Q_Shield_NoQ_Aligned"]["ue_energy_per_completed_task_j"]["mean"]
        assert abs(l3_j - noq_j) < 1e-12, f"Mismatch L3 vs Q_Shield_NoQ_Aligned at {st}: {l3_j} vs {noq_j}"

    print("\n=== V3 UNIFIED EXPERIMENTS COMPLETE ===", flush=True)
    for st in STRESS_CAPS:
        print(f"\n--- {st} ---")
        for pol in (
            "Original_QECO", "Nominal_QECO_Fixed", "Greedy_Rule", "Stress_QECO",
            "Stress_QECO_Aligned", "CMDP_DRL", "Lyapunov_DPP", "Binary_SafeRL",
            "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA",
        ):
            d = part_a["summary"][st][pol]
            print(
                f"  {pol:26s} | UE={d['ue_energy_j']['mean']:6.2f} | "
                f"J/c={d['ue_energy_per_completed_task_j']['mean']:.4f} | "
                f"Viol={100*d['deadline_violation_fraction']['mean']:5.2f}%"
            )


if __name__ == "__main__":
    main()
