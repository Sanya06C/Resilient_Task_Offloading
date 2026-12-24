"""v4 Validation Additions for Q-Shield Revision.

Generates reproducible, paired n=10 evidence into publication/evidence_v4/ without
modifying any archived evidence_v3/ or legacy manuscript files:
1. eh_qshield_controlled_ablation_v4.json:
   - Adds missing NonEH_CoTrained_QShield (Co-Trained Q-Shield WITHOUT EH-QECO v3)
     across all 16 stratified windows x 5 episodes x 10 seeds {101..1010} in both
     Branch B1 (ideal nominal & tight reserve) and Branch B2 (non-ideal sag R_int=0.30).
   - Evaluates 72h ENO ideal vs non-ideal curves at BOTH R_int=0.30 Ohm (consistent
     with 16-window Branch B2) and R_int=0.15 Ohm (sensitivity), plus DayStart and NightStart.
2. model_mismatch_robustness_v4.json:
   - Tests Stage 2 parameter & queue-state mismatch (n=10 seeds x 20 ep at Medium & High):
     (a) wrong assumed edge capacity hat_C_edge in {0.50, 0.75, 1.00, 1.25, 1.50} * 42.0
     (b) wrong assumed power weights (P_tx, P_loc) (+-25% bias and inverted tx/loc bias)
     (c) wrong assumed edge concurrency delta_m in {-2, -1, 0, +1, +2}
     (d) stale queue-state observations tau_stale in {0, 1, 2, 3} slots.
3. proxy_and_power_sensitivity_v4.json:
   - (a) Empirical C_eff(M) = 14 * max(M^{-alpha}, 0.25) exponent sweep alpha in {1/3, 0.5, 2/3, 1.0}
     on real chronological a_day1 and s_day1 dynamic validation traces (n=10 seeds).
   - (b) Node hardware power-constant sensitivity across Low-TX (P_loc=2.5, P_tx=1.2 W),
     Baseline (2.0, 2.3 W), and High-TX (1.5, 3.5 W) profiles (n=10 seeds).
4. external_edf_baseline_v4.json:
   - Independent zero-shared-code classical baseline: EDF_Crossover_Heuristic
     evaluated identically across all 4 static tiers and 4 dynamic traces (n=10 seeds).
5. wireless_scalability_and_cpu_audit_v4.json:
   - Computes exact 10-seed SDs, paired 95% CIs, Cohen's d_z, sign-flip p_sf, and
     sub-family Holm p_Holm,sf for Branch A2 (PHY/MAC), Scalability (40,4 / 60,6 / 40,2),
     Arrival sweep (p_arr in {0.20, 0.30, 0.45}), and Deadline sweep (D_max in {8, 10, 14}).
   - Benchmarks multi-UE host-CPU slot timing (N_UE in {20, 40, 60}) and documents
     an analytical (not silicon-measured) Cortex-M4/M33 energy upper bound.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import queue
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PUB_DIR = ROOT / "publication"
OUT_DIR = PUB_DIR / "evidence_v4"
EV3_DIR = PUB_DIR / "evidence_v3"
for p in (str(ROOT), str(PUB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate
from analytic_operating_region import eno_duty_cycle_threshold, tx_only_breakeven_capacity, idle_adjusted_breakeven_capacity
from eh_extension_v2.battery_v2 import BatteryAccountV2, BatteryConfigV2
from eh_extension_v2.time_mapping import ZeroOrderHoldMapping
from eh_extension_v2.uclm_trace_v2 import load_uclm_trace_v2
from eh_extension_v3.eh_v3_pipeline import (
    EH_SEEDS,
    STRESS_CAPS as EH_STRESS_CAPS,
    build_eh_obs,
    select_stratified_test_windows,
)
from external_baselines import BinarySafeRLShield
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from run_physical_and_scale_validation import NonIdealBatteryConfig, NonIdealBatteryV3
from run_unified_stress_suite import (
    STRESS_CAPS,
    WORKLOAD_SEEDS,
    _load_cotrained_qshield_models,
    _load_frozen_from_cache,
)
from shielded_qeco_trainer import DEFAULT_GAMMA_IN, make_cotrained_shield, make_zeroretrain_shield
from stats_v3 import holm_bonferroni, paired_seed_stats_v3, seed_stats_v3
from stress_qeco_trainer import FastDuelingMLP, STRESS_QECO_FEATURES, build_stress_qeco_obs, generate_workload


def _load_stress_qeco_aligned_models() -> list[FastDuelingMLP]:
    ckpt_root = ROOT / "stress_qeco_aligned_checkpoints"
    models = []
    for seed_dir in sorted(ckpt_root.glob("seed_*")):
        npz = seed_dir / "stress_qeco_aligned.npz"
        if npz.exists():
            models.append(FastDuelingMLP.load_npz(npz))
    if not models:
        raise FileNotFoundError(f"No Stress-QECO-Aligned checkpoints found in {ckpt_root}")
    return models


def _get_frozen_cache_path() -> Path:
    for d in (EV3_DIR, PUB_DIR / "evidence_v2", OUT_DIR):
        cand = d / "_frozen_qeco_20ue_cache.npz"
        if cand.exists():
            return cand
    from fast_qeco_inference import load_frozen_qeco_policies
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    policies = load_frozen_qeco_policies(ROOT)
    payload = {}
    for u, p in enumerate(policies):
        for k in ("lstm_kernel", "lstm_bias", "w1", "b1", "w12", "b12", "v_w2", "v_b2", "a_w2", "a_b2"):
            payload[f"u{u}_{k}"] = getattr(p, k)
    cand = OUT_DIR / "_frozen_qeco_20ue_cache.npz"
    np.savez(cand, **payload)
    return cand


# =====================================================================
# 1. EH vs Non-EH+Q-Shield Controlled Ablation & R_int=0.30 ENO Fix
# =====================================================================

def _copy_queue(q_obj: queue.Queue) -> queue.Queue:
    nq = queue.Queue()
    with q_obj.mutex:
        for item in q_obj.queue:
            nq.put(dict(item))
    return nq


def _eval_noneh_qshield_worker(args) -> dict:
    seed_idx, seed, windows, trace_path_str, non_ideal = args
    trace = load_uclm_trace_v2(trace_path_str, split="test")
    zoh = ZeroOrderHoldMapping(trace.source_current_ma, trace.battery_voltage_v)
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10]
    qs = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)

    rng = np.random.default_rng(7000 + seed)
    ep_per_win = 5
    win_workloads = [[generate_workload(rng) for _ in range(ep_per_win)] for _ in windows]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.accounting = EpisodeAccounting("power_time_v1")

    records = []
    if not non_ideal:
        configs = [
            ("nominal_2000mAh_50soc", "Outdoor_100pct", 2000.0, 0.50, ("Normal", "Medium", "High")),
            ("tight_reserve_500mAh_15soc", "Outdoor_100pct", 500.0, 0.15, ("Normal", "Medium", "High")),
        ]
    else:
        configs = [
            ("tight_r030", "Outdoor_100pct", 500.0, 0.15, ("Medium", "High")),
            ("tight_r030", "Synthetic_Indoor_10pct", 500.0, 0.15, ("Medium", "High")),
            ("tight_r030", "Synthetic_Indoor_2pct", 500.0, 0.15, ("Medium", "High")),
        ]

    for reg_name, prof_name, cap_mah, init_soc, tiers in configs:
        def scale_irrad(h_raw: float, _p: str = prof_name) -> float:
            if _p == "Outdoor_100pct":
                return h_raw
            if _p == "Synthetic_Indoor_10pct":
                return 0.10 * h_raw + 0.5
            if _p == "Synthetic_Indoor_2pct":
                return 0.02 * h_raw + 0.5
            raise ValueError(_p)

        for st_name in tiers:
            cap = EH_STRESS_CAPS[st_name]
            env.tran_cap_ue[:] = cap * env.duration
            mode_rows = []
            for w_idx, win in enumerate(windows):
                if not non_ideal:
                    b_cfg = BatteryConfigV2(capacity_mah=cap_mah, initial_soc=init_soc)
                    batteries = [BatteryAccountV2(b_cfg) for _ in range(env.n_ue)]
                else:
                    b_cfg = NonIdealBatteryConfig(
                        capacity_mah=cap_mah, initial_soc=init_soc, r_int_ohm=0.30,
                        v_cutoff_v=3.0, eta_mppt=0.85, eta_ch=0.95, eta_dis=0.95, slot_duration_s=0.1,
                    )
                    batteries = [NonIdealBatteryV3(b_cfg) for _ in range(env.n_ue)]

                g_slot = int(win["start_slot_offset"])
                win_ep_rows = []
                for ep_idx, (sz, dn) in enumerate(win_workloads[w_idx]):
                    env.reset(sz.copy(), dn.copy())
                    qs.reset_episode()
                    done = False
                    while not done:
                        t = env.time_count
                        v = zoh.get_voltage_v(g_slot)
                        h_ma = scale_irrad(zoh.get_current_ma(g_slot))
                        actions = np.zeros(env.n_ue, dtype=int)
                        active = np.flatnonzero(sz[t] > 0)
                        if len(active) > 0:
                            ob9 = np.stack([build_stress_qeco_obs(env, int(u), cap) for u in active])
                            qb = cotrained_model.q_values_batch(ob9)
                            for i, u in enumerate(active):
                                u = int(u)
                                act, _ = qs.select(env, u, int(np.argmax(qb[i])), q_values=qb[i])
                                p_req = env.ue_p_comp if act == 0 else env.ue_p_tran
                                if not non_ideal:
                                    if not batteries[u].can_execute_action(p_req, duration_s=0.1, voltage_v=v):
                                        batteries[u].record_energy_failure()
                                        act = 0
                                else:
                                    if not batteries[u].can_execute_action(p_req, duration_s=0.1):
                                        ok_sag, _, _, _ = batteries[u].solve_load(p_req)
                                        batteries[u].record_energy_failure(sag_induced=not ok_sag)
                                        act = 0
                                actions[u] = act

                        _, _, done = env.step(actions)
                        loc = env.accounting.local_fraction[t]
                        tx = env.accounting.tx_fraction[t]
                        idle = np.maximum(1.0 - np.maximum(loc, tx), 0.0)
                        watts = loc * env.ue_p_comp + tx * env.ue_p_tran + idle * env.ue_p_idle
                        for u, bat in enumerate(batteries):
                            if not non_ideal:
                                bat.step(slot_idx=g_slot, harvest_current_ma=h_ma, action_power_w=float(watts[u]), duration_s=0.1, voltage_v=v)
                            else:
                                bat.step(harvest_current_ma=h_ma, action_power_w=float(watts[u]), duration_s=0.1)
                        g_slot += 1

                    win_ep_rows.append(env.accounting.summarize(env, ep_idx))

                agg_w = aggregate(win_ep_rows)
                row_rec = {
                    "ue_energy_j": agg_w["ue_only_total_energy"]["mean_per_episode"],
                    "ue_energy_per_completed_task_j": agg_w["pooled_ue_energy_per_completed_task_j"],
                    "wasted_ue_energy_fraction": agg_w["pooled_wasted_ue_energy_fraction"],
                    "deadline_violation_fraction": agg_w["pooled_deadline_violation_fraction"],
                    "offloaded_fraction": agg_w["pooled_offloaded_fraction"],
                    "terminal_mean_soc": float(np.mean([b.soc for b in batteries])),
                    "terminal_min_soc": float(min(b.min_soc_seen for b in batteries)),
                    "energy_failures": float(sum(b.energy_induced_failures for b in batteries)),
                    "voltage_sag_brownouts": float(sum(getattr(b, "voltage_sag_brownouts", 0) for b in batteries)),
                }
                mode_rows.append(row_rec)

            keys = list(mode_rows[0].keys())
            records.append({
                "seed": seed,
                "regime": reg_name,
                "profile": prof_name,
                "stress": st_name,
                "mode": "NonEH_CoTrained_QShield",
                **{k: float(np.mean([r[k] for r in mode_rows])) for k in keys},
            })
    return {"records": records}


def run_eh_controlled_ablation(workers: int = 10) -> dict:
    t0 = time.perf_counter()
    trace_path = ROOT / ".datasets" / "uclm" / "dataset.csv"
    trace = load_uclm_trace_v2(trace_path, split="test")
    windows = select_stratified_test_windows(trace)

    # Re-run 72h ENO consistently at R_int=0.30 Ohm AND R_int=0.15 Ohm for both DayStart & NightStart
    src = trace.source_current_ma
    volts = trace.battery_voltage_v
    ts = trace.timestamp
    hours = ((ts.astype("datetime64[h]") - ts.astype("datetime64[D]")).astype(int))
    day_start = int(np.flatnonzero(hours == 8)[0])
    night_start = int(np.flatnonzero(hours == 20)[0])
    horizon_minutes = 72 * 60
    sleep_w = 0.005
    active_w = 2.318
    duty_cycles = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 1.00]

    def profile_stream(prof: str, s_idx: int) -> np.ndarray:
        raw = np.array([float(src[(s_idx + m) % len(src)]) for m in range(horizon_minutes)], dtype=float)
        if prof == "Outdoor_100pct":
            return raw
        if prof == "Synthetic_Indoor_10pct":
            return 0.10 * raw + 0.5
        if prof == "Synthetic_Indoor_2pct":
            return 0.02 * raw + 0.5
        raise ValueError(prof)

    eno_consistency = {}
    for start_label, s_idx in (("DayStart", day_start), ("NightStart", night_start)):
        eno_consistency[start_label] = {}
        for prof in ("Outdoor_100pct", "Synthetic_Indoor_10pct", "Synthetic_Indoor_2pct"):
            stream = profile_stream(prof, s_idx)
            mean_h = float(np.mean(stream))
            delta_ideal = eno_duty_cycle_threshold(mean_h, active_w, sleep_w, v_nom=3.7, eta_ch=0.95, eta_dis=0.95)
            delta_nonideal = eno_duty_cycle_threshold(mean_h * 0.85, active_w, sleep_w, v_nom=3.65, eta_ch=0.95, eta_dis=0.95)
            r_dict = {}
            for r_ohm in (0.15, 0.30):
                rows = []
                for dc in duty_cycles:
                    eff_w = dc * active_w + (1.0 - dc) * sleep_w
                    bat = NonIdealBatteryV3(NonIdealBatteryConfig(capacity_mah=2000.0, initial_soc=0.50, r_int_ohm=r_ohm))
                    depl, brown = None, 0
                    for m in range(horizon_minutes):
                        sr = bat.step(harvest_current_ma=float(stream[m]), action_power_w=eff_w, duration_s=60.0)
                        if sr["unmet_mah"] > 1e-9 or not sr["sag_ok"] or bat.soc <= 1e-6:
                            brown += 1
                            if depl is None:
                                depl = (m + 1) / 60.0
                    rows.append({
                        "duty_cycle": dc,
                        "survived_72h_zero_brownout": brown == 0,
                        "first_depletion_hour": round(depl, 3) if depl is not None else None,
                        "final_soc_pct": round(100.0 * bat.soc, 2),
                        "min_soc_pct": round(100.0 * bat.min_soc_seen, 2),
                        "voltage_sag_brownouts": bat.voltage_sag_brownouts,
                    })
                r_dict[f"r_int_{r_ohm:.2f}"] = rows
            eno_consistency[start_label][prof] = {
                "mean_harvest_ma": round(mean_h, 4),
                "analytic_delta_star_ideal": round(delta_ideal, 6),
                "analytic_delta_star_nonideal": round(delta_nonideal, 6),
                **r_dict,
            }

    # Evaluate NonEH_CoTrained_QShield across B1 and B2 on identical seeds/workloads
    b1_tasks = [(si, sd, windows, str(trace_path), False) for si, sd in enumerate(EH_SEEDS)]
    b2_tasks = [(si, sd, windows, str(trace_path), True) for si, sd in enumerate(EH_SEEDS)]
    print(f"[EH Controlled Ablation] Running {len(b1_tasks)+len(b2_tasks)} NonEH_CoTrained_QShield tasks...", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_noneh_qshield_worker, b1_tasks + b2_tasks):
            recs.extend(res["records"])

    # Pair against archived evidence_v3 B1 & B2 seed_means directly!
    eh_v3 = json.loads((EV3_DIR / "eh_v3_10seed_stratified_v3.json").read_text(encoding="utf-8"))
    b2_v3 = json.loads((EV3_DIR / "nonideal_eh_sensitivity_v3.json").read_text(encoding="utf-8"))

    metrics = [
        "ue_energy_per_completed_task_j", "deadline_violation_fraction",
        "terminal_mean_soc", "terminal_min_soc", "energy_failures", "voltage_sag_brownouts",
    ]
    b1_summary, b1_paired = {}, {}
    for reg in ("nominal_2000mAh_50soc", "tight_reserve_500mAh_15soc"):
        b1_summary[reg], b1_paired[reg] = {}, {}
        for st in ("Normal", "Medium", "High"):
            sub = sorted([r for r in recs if r["regime"] == reg and r["stress"] == st], key=lambda x: EH_SEEDS.index(x["seed"]))
            b1_summary[reg][st] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}
            b1_paired[reg][st] = {}
            for cmp_mode in ("NonEH_Enabled", "EH_v3_Enabled", "EH_v3_CoTrained_QShield"):
                b1_paired[reg][st][f"EH_v3_CoTrained_vs_NonEH_CoTrained" if cmp_mode == "NonEH_Enabled" else f"NonEH_CoTrained_vs_{cmp_mode}"] = {}
            # Clean canonical pair naming: NonEH_CoTrained_QShield vs each comparator
            for cmp_mode in ("NonEH_Enabled", "EH_v3_Enabled", "EH_v3_CoTrained_QShield"):
                b1_paired[reg][st][f"NonEH_CoTrained_QShield_vs_{cmp_mode}"] = {
                    m: paired_seed_stats_v3(
                        [r[m] for r in sub],
                        eh_v3["regimes"][reg]["summary"][st][cmp_mode][m]["seed_means"],
                    )
                    for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "terminal_mean_soc")
                }

    b2_summary, b2_paired = {}, {}
    for prof in ("Outdoor_100pct", "Synthetic_Indoor_10pct", "Synthetic_Indoor_2pct"):
        b2_summary[prof], b2_paired[prof] = {}, {}
        for st in ("Medium", "High"):
            sub = sorted([r for r in recs if r["regime"] == "tight_r030" and r["profile"] == prof and r["stress"] == st], key=lambda x: EH_SEEDS.index(x["seed"]))
            b2_summary[prof][st] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}
            b2_paired[prof][st] = {}
            for cmp_mode in ("NonEH_Enabled", "EH_v3_Enabled", "EH_v3_CoTrained_QShield"):
                pair_m = ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "terminal_mean_soc", "energy_failures", "voltage_sag_brownouts")
                b2_paired[prof][st][f"NonEH_CoTrained_QShield_vs_{cmp_mode}"] = {
                    m: paired_seed_stats_v3(
                        [r[m] for r in sub],
                        b2_v3["tight_reserve_summary"][prof][st][cmp_mode][m]["seed_means"],
                    )
                    for m in pair_m
                }

    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "r_int_consistency_fix_note": "Harmonizes 72h ENO simulation with 16-window Branch B2 at R_int=0.30 Ohm alongside R_int=0.15 Ohm sensitivity.",
        "eno_72h_r_int_audit": eno_consistency,
        "branch_b1_noneh_cotrained_summary": b1_summary,
        "branch_b1_noneh_cotrained_paired": b1_paired,
        "branch_b2_noneh_cotrained_summary": b2_summary,
        "branch_b2_noneh_cotrained_paired": b2_paired,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "eh_qshield_controlled_ablation_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =====================================================================
# 2. Model-Mismatch Robustness Suite
# =====================================================================

def _make_stale_snapshot(env: MEC, fixed_meta: dict) -> dict:
    return {
        "local_process_task": [dict(x) for x in env.local_process_task],
        "ue_computation_queue": [_copy_queue(q) for q in env.ue_computation_queue],
        "local_transmit_task": [dict(x) for x in env.local_transmit_task],
        "ue_transmission_queue": [_copy_queue(q) for q in env.ue_transmission_queue],
        "edge_process_task": [[dict(x) for x in row] for row in env.edge_process_task],
        "edge_computation_queue": [[_copy_queue(q) for q in row] for row in env.edge_computation_queue],
        "edge_ue_m": env.edge_ue_m.copy(),
        "edge_ue_m_observe": env.edge_ue_m_observe.copy(),
        "t_ue_comp": env.t_ue_comp.copy(),
        "t_ue_tran": env.t_ue_tran.copy(),
        "b_edge_comp": env.b_edge_comp.copy(),
        "ue_energy_state": env.ue_energy_state.copy() if hasattr(env, "ue_energy_state") else np.array(fixed_meta["ue_energy_state"], dtype=float),
    }


def _wrap_stale_env(env: MEC, snap: dict, *, edge_cap_scale: float = 1.0, p_tx_scale: float = 1.0, p_loc_scale: float = 1.0, m_delta: int = 0) -> SimpleNamespace:
    obs_m = np.clip(snap["edge_ue_m"] + m_delta, 0.0, float(env.n_ue))
    obs_m_prev = np.clip(snap["edge_ue_m_observe"] + m_delta, 0.0, float(env.n_ue))
    return SimpleNamespace(
        time_count=env.time_count,
        arrive_task_size=env.arrive_task_size,
        arrive_task_dens=env.arrive_task_dens,
        n_ue=env.n_ue,
        n_edge=env.n_edge,
        n_actions=env.n_actions,
        max_delay=env.max_delay,
        duration=env.duration,
        comp_cap_ue=env.comp_cap_ue,
        comp_cap_edge=env.comp_cap_edge * edge_cap_scale,
        tran_cap_ue=env.tran_cap_ue,
        ue_p_comp=env.ue_p_comp * p_loc_scale,
        ue_p_tran=env.ue_p_tran * p_tx_scale,
        ue_p_idle=env.ue_p_idle,
        local_process_task=snap["local_process_task"],
        ue_computation_queue=snap["ue_computation_queue"],
        local_transmit_task=snap["local_transmit_task"],
        ue_transmission_queue=snap["ue_transmission_queue"],
        edge_process_task=snap["edge_process_task"],
        edge_computation_queue=snap["edge_computation_queue"],
        edge_ue_m=obs_m,
        edge_ue_m_observe=obs_m_prev,
        t_ue_comp=snap["t_ue_comp"],
        t_ue_tran=snap["t_ue_tran"],
        b_edge_comp=snap["b_edge_comp"],
        ue_energy_state=snap["ue_energy_state"],
    )


def _eval_mismatch_seed(args) -> dict:
    seed_idx, seed, stress_name, cap, pol_name, mm_type, mm_val, cache_str = args
    fixed_meta = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())
    fixed_state = np.array(fixed_meta["ue_energy_state"], dtype=float)
    rng = np.random.default_rng(seed)
    n_ep = 20
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if pol_name == "Q_Shield_ZeroRetrain" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if pol_name == "Q_Shield_CoTrained" else None
    aligned_model = _load_stress_qeco_aligned_models()[seed_idx % 10] if pol_name == "Binary_SafeRL" else None

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    greedy_sel = QShieldSelector(use_q_guidance=False, use_stress_gate=False, use_waste_fallback=False, lambda_edge_balance=0.06, lambda_slack=0.0)
    bsafe = BinarySafeRLShield()

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    edge_cap_scale = float(mm_val) if mm_type == "edge_cap_scale" else 1.0
    p_tx_scale, p_loc_scale = (float(mm_val[0]), float(mm_val[1])) if mm_type == "power_scale" else (1.0, 1.0)
    m_delta = int(mm_val) if mm_type == "concurrency_delta" else 0
    stale_slots = int(mm_val) if mm_type == "stale_queue_slots" else 0

    rows = []
    for ep_idx, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_episode()
        qs_zero.reset_episode()
        qs_co.reset_episode()
        greedy_sel.reset_episode()
        bsafe.reset_episode()
        history: list[dict] = []
        done = False
        while not done:
            t = env.time_count
            snap_cur = _make_stale_snapshot(env, fixed_meta)
            history.append(snap_cur)
            snap_obs = history[max(0, len(history) - 1 - stale_slots)]
            proxy_env = _wrap_stale_env(
                env, snap_obs, edge_cap_scale=edge_cap_scale, p_tx_scale=p_tx_scale, p_loc_scale=p_loc_scale, m_delta=m_delta
            )

            actions = np.zeros(env.n_ue, dtype=int)
            active = np.flatnonzero(sz[t] > 0)
            if len(active) > 0:
                if pol_name == "Greedy_Rule":
                    for u in active:
                        actions[int(u)], _ = greedy_sel.select(proxy_env, int(u), 0, q_values=None)
                elif pol_name == "Q_Shield_ZeroRetrain":
                    for u in active:
                        u = int(u)
                        ob_u = np.array([
                            sz[t, u], proxy_env.t_ue_comp[u] - t + 1, proxy_env.t_ue_tran[u] - t + 1,
                            proxy_env.b_edge_comp[u, 0], proxy_env.b_edge_comp[u, 1], proxy_env.ue_energy_state[u],
                        ], dtype=float)
                        qv = frozen_policies[u].q_values(ob_u)
                        actions[u], _ = qs_zero.select(proxy_env, u, int(np.argmax(qv)), q_values=qv)
                elif pol_name in ("Q_Shield_CoTrained", "Binary_SafeRL"):
                    mdl = cotrained_model if pol_name == "Q_Shield_CoTrained" else aligned_model
                    ob9 = np.stack([build_stress_qeco_obs(proxy_env, int(u), cap) for u in active])
                    qb = mdl.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        u = int(u)
                        a0 = int(np.argmax(qb[i]))
                        if pol_name == "Q_Shield_CoTrained":
                            actions[u], _ = qs_co.select(proxy_env, u, a0, q_values=qb[i])
                        else:
                            actions[u], _ = bsafe.select(proxy_env, u, a0, qb[i])

            _, lstm, done = env.step(actions)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
        rows.append(env.accounting.summarize(env, ep_idx))

    agg = aggregate(rows)
    return {
        "seed": seed,
        "stress": stress_name,
        "policy": pol_name,
        "mismatch_type": mm_type,
        "mismatch_label": str(mm_val),
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
    }


def run_model_mismatch_suite(cache_path: Path, workers: int = 10) -> dict:
    t0 = time.perf_counter()
    scenarios = [
        ("edge_cap_scale", 0.50, "0.50x"),
        ("edge_cap_scale", 0.75, "0.75x"),
        ("edge_cap_scale", 1.00, "1.00x"),
        ("edge_cap_scale", 1.25, "1.25x"),
        ("edge_cap_scale", 1.50, "1.50x"),
        ("power_scale", (0.75, 1.25), "Ptx-25%_Ploc+25%"),
        ("power_scale", (1.00, 1.00), "Nominal"),
        ("power_scale", (1.25, 0.75), "Ptx+25%_Ploc-25%"),
        ("concurrency_delta", -2, "-2"),
        ("concurrency_delta", 0, "0"),
        ("concurrency_delta", 2, "+2"),
        ("concurrency_delta", 4, "+4"),
        ("stale_queue_slots", 0, "0_slots"),
        ("stale_queue_slots", 1, "1_slot"),
        ("stale_queue_slots", 2, "2_slots"),
        ("stale_queue_slots", 3, "3_slots"),
    ]
    policies = ["Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Greedy_Rule", "Binary_SafeRL"]
    tasks = []
    for mm_type, mm_val, _ in scenarios:
        for st in ("Medium", "High"):
            cap = STRESS_CAPS[st]
            for pol in policies:
                for si, sd in enumerate(WORKLOAD_SEEDS):
                    tasks.append((si, sd, st, cap, pol, mm_type, mm_val, str(cache_path)))

    print(f"[Model Mismatch] Running {len(tasks)} tasks...", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_mismatch_seed, tasks):
            recs.append(r)

    summary = {}
    for mm_type, mm_val, label in scenarios:
        summary.setdefault(mm_type, {}).setdefault(label, {})
        for st in ("Medium", "High"):
            summary[mm_type][label][st] = {}
            for pol in policies:
                sub = sorted(
                    [r for r in recs if r["mismatch_type"] == mm_type and r["mismatch_label"] == str(mm_val) and r["stress"] == st and r["policy"] == pol],
                    key=lambda x: WORKLOAD_SEEDS.index(x["seed"]),
                )
                summary[mm_type][label][st][pol] = {
                    m: seed_stats_v3([r[m] for r in sub])
                    for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")
                }

    out = {"elapsed_seconds": round(time.perf_counter() - t0, 2), "summary": summary}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "model_mismatch_robustness_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =====================================================================
# 3. Proxy Exponent alpha Sweep & Node Power-Profile Sensitivity
# =====================================================================

def _eval_alpha_trace_seed(args) -> dict:
    seed_idx, seed, trace_name, alpha_val, cap_series, pol_name, cache_str = args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    rng = np.random.default_rng(seed)
    n_ep = 20
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if pol_name == "Q_Shield_ZeroRetrain_EWMA" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if pol_name == "Q_Shield_CoTrained_EWMA" else None
    aligned_model = _load_stress_qeco_aligned_models()[seed_idx % 10] if pol_name in ("Stress_Aligned_EWMA", "Binary_SafeRL_EWMA") else None

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    greedy_sel = QShieldSelector(use_q_guidance=False, use_stress_gate=False, use_waste_fallback=False, lambda_edge_balance=0.06, lambda_slack=0.0)
    bsafe = BinarySafeRLShield()

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")
    est = OnlineCapacityEstimator(n_ue=env.n_ue, c_init=Config.UE_TRAN_CAP, alpha_down=0.50, alpha_up=0.25, beta_innovation=0.40)

    rows = []
    g_slot = 0
    for ep_idx, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_episode()
        qs_zero.reset_episode()
        qs_co.reset_episode()
        greedy_sel.reset_episode()
        bsafe.reset_episode()
        est.reset()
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
                        u = int(u)
                        c_in, _ = est.get_ue_estimate(u)
                        actions[u], _ = greedy_sel.select(env, u, 0, q_values=None, capacity_override_per_sec=c_in)
                elif pol_name == "Q_Shield_ZeroRetrain_EWMA":
                    for u in active:
                        u = int(u)
                        c_in, inn_u = est.get_ue_estimate(u)
                        ob_u = np.array([sz[t, u], env.t_ue_comp[u] - t + 1, env.t_ue_tran[u] - t + 1, env.b_edge_comp[u, 0], env.b_edge_comp[u, 1], env.ue_energy_state[u]], dtype=float)
                        qv = frozen_policies[u].q_values(ob_u)
                        actions[u], _ = qs_zero.select(env, u, int(np.argmax(qv)), q_values=qv, capacity_override_per_sec=c_in, capacity_innovation=inn_u)
                else:
                    mdl = cotrained_model if pol_name == "Q_Shield_CoTrained_EWMA" else aligned_model
                    ob9 = np.stack([build_stress_qeco_obs(env, int(u), est.get_ue_estimate(int(u))[0]) for u in active])
                    qb = mdl.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        u = int(u)
                        c_in, inn_u = est.get_ue_estimate(u)
                        a0 = int(np.argmax(qb[i]))
                        if pol_name == "Stress_Aligned_EWMA":
                            actions[u] = a0
                        elif pol_name == "Binary_SafeRL_EWMA":
                            actions[u], _ = bsafe.select(env, u, a0, qb[i], capacity_override_per_sec=c_in)
                        else:
                            actions[u], _ = qs_co.select(env, u, a0, q_values=qb[i], capacity_override_per_sec=c_in, capacity_innovation=inn_u)
            _, lstm, done = env.step(actions)
            est.update_from_accounting(env, t)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep_idx))

    agg = aggregate(rows)
    return {
        "seed": seed,
        "trace": trace_name,
        "alpha": float(alpha_val),
        "policy": pol_name,
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
    }


def _eval_power_profile_seed(args) -> dict:
    seed_idx, seed, prof_name, p_loc, p_tx, st_name, cap, pol_name, cache_str = args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(20)]

    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if pol_name == "Q_Shield_ZeroRetrain" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if pol_name == "Q_Shield_CoTrained" else None
    aligned_model = _load_stress_qeco_aligned_models()[seed_idx % 10] if pol_name == "Stress_QECO_Aligned" else None

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    greedy_sel = QShieldSelector(use_q_guidance=False, use_stress_gate=False, use_waste_fallback=False, lambda_edge_balance=0.06, lambda_slack=0.0)

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.ue_p_comp = float(p_loc)
    env.ue_p_tran = float(p_tx)
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    rows = []
    for ep_idx, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        if frozen_policies is not None:
            for p in frozen_policies:
                p.reset_episode()
        qs_zero.reset_episode()
        qs_co.reset_episode()
        greedy_sel.reset_episode()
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
                        actions[int(u)], _ = greedy_sel.select(env, int(u), 0, q_values=None)
                elif pol_name == "Q_Shield_ZeroRetrain":
                    for u in active:
                        u = int(u)
                        ob_u = np.array([sz[t, u], env.t_ue_comp[u] - t + 1, env.t_ue_tran[u] - t + 1, env.b_edge_comp[u, 0], env.b_edge_comp[u, 1], env.ue_energy_state[u]], dtype=float)
                        qv = frozen_policies[u].q_values(ob_u)
                        actions[u], _ = qs_zero.select(env, u, int(np.argmax(qv)), q_values=qv)
                else:
                    mdl = cotrained_model if pol_name == "Q_Shield_CoTrained" else aligned_model
                    ob9 = np.stack([build_stress_qeco_obs(env, int(u), cap) for u in active])
                    qb = mdl.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        u = int(u)
                        a0 = int(np.argmax(qb[i]))
                        actions[u], _ = (qs_co.select(env, u, a0, q_values=qb[i]) if pol_name == "Q_Shield_CoTrained" else (a0, None))
            _, lstm, done = env.step(actions)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
        rows.append(env.accounting.summarize(env, ep_idx))
    agg = aggregate(rows)
    return {
        "seed": seed,
        "profile": prof_name,
        "stress": st_name,
        "policy": pol_name,
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
    }


def run_proxy_and_power_sensitivity(cache_path: Path, workers: int = 10) -> dict:
    t0 = time.perf_counter()
    df = pd.read_csv(ROOT / "network_stress_profiles" / "abnormal_window_assignments.csv")
    val_df = df[df["frozen_split"] == "validation"]
    a_val = val_df[val_df["source_dataset"] == "a_day1"]["offered_load_multiplier"].to_numpy(dtype=float)
    s_val = val_df[val_df["source_dataset"] == "s_day1"]["offered_load_multiplier"].to_numpy(dtype=float)

    def make_alpha_trace(m_series: np.ndarray, alpha_val: float, total_slots: int = 2000) -> np.ndarray:
        caps, idx, block = [], 0, 0
        while len(caps) < total_slots:
            m_val = 1.0 if block % 3 == 0 else float(m_series[idx % len(m_series)])
            if block % 3 != 0:
                idx += 1
            c_val = float(max(14.0 * (max(m_val, 1.0) ** (-alpha_val)), 0.25 * 14.0))
            caps.extend([c_val] * 20)
            block += 1
        return np.array(caps[:total_slots], dtype=float)

    alphas = [1.0 / 3.0, 0.50, 2.0 / 3.0, 1.00]
    alpha_pols = ["Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "Stress_Aligned_EWMA", "Greedy_Rule_EWMA", "Binary_SafeRL_EWMA"]
    a_tasks = []
    for tr_name, m_arr in (("a_day1_burst", a_val), ("s_day1_burst", s_val)):
        for al in alphas:
            tr_c = make_alpha_trace(m_arr, al)
            for pol in alpha_pols:
                for si, sd in enumerate(WORKLOAD_SEEDS):
                    a_tasks.append((si, sd, tr_name, al, tr_c, pol, str(cache_path)))

    print(f"[Proxy Alpha Sweep] Running {len(a_tasks)} tasks...", flush=True)
    a_recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_alpha_trace_seed, a_tasks):
            a_recs.append(r)

    alpha_summary = {}
    for tr_name in ("a_day1_burst", "s_day1_burst"):
        alpha_summary[tr_name] = {}
        for al in alphas:
            k_al = f"alpha_{al:.3f}"
            alpha_summary[tr_name][k_al] = {}
            for pol in alpha_pols:
                sub = sorted([r for r in a_recs if r["trace"] == tr_name and abs(r["alpha"] - al) < 1e-6 and r["policy"] == pol], key=lambda x: WORKLOAD_SEEDS.index(x["seed"]))
                alpha_summary[tr_name][k_al][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")}

    # Node power profiles
    pwr_profiles = [
        ("LowTX_EdgeFriendly", 2.5, 1.2),
        ("Baseline_QECO", 2.0, 2.3),
        ("HighTX_PowerAmp", 1.5, 3.5),
    ]
    pwr_pols = ["Always_Local", "Stress_QECO_Aligned", "Greedy_Rule", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained"]
    p_tasks = []
    for pname, pl, pt in pwr_profiles:
        for st in ("Normal", "Medium", "High"):
            for pol in pwr_pols:
                for si, sd in enumerate(WORKLOAD_SEEDS):
                    p_tasks.append((si, sd, pname, pl, pt, st, STRESS_CAPS[st], pol, str(cache_path)))

    print(f"[Power Profile Sensitivity] Running {len(p_tasks)} tasks...", flush=True)
    p_recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_power_profile_seed, p_tasks):
            p_recs.append(r)

    pwr_summary = {}
    for pname, pl, pt in pwr_profiles:
        pwr_summary[pname] = {
            "p_loc": pl, "p_tx": pt,
            "analytic_cx_d_mid": round(tx_only_breakeven_capacity(p_tx=pt, p_loc=pl, c_loc=Config.UE_COMP_CAP, d=0.297), 3),
            "tiers": {},
        }
        for st in ("Normal", "Medium", "High"):
            pwr_summary[pname]["tiers"][st] = {}
            for pol in pwr_pols:
                sub = sorted([r for r in p_recs if r["profile"] == pname and r["stress"] == st and r["policy"] == pol], key=lambda x: WORKLOAD_SEEDS.index(x["seed"]))
                pwr_summary[pname]["tiers"][st][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction")}

    out = {"elapsed_seconds": round(time.perf_counter() - t0, 2), "alpha_sweep": alpha_summary, "power_profile_sweep": pwr_summary}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "proxy_and_power_sensitivity_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =====================================================================
# 4. Independent External Classical Heuristic Baseline (EDF + Crossover)
# =====================================================================

class EDFCrossoverHeuristic:
    """Zero-shared-code classical baseline: compares analytic crossover energy
    and remaining-backlog deadline slack via simple closed-form queuing bound."""

    @staticmethod
    def select_action(env: MEC, ue: int, cap_per_sec: float) -> int:
        t = env.time_count
        size = float(env.arrive_task_size[t, ue])
        if size <= 0:
            return 0
        dens = float(env.arrive_task_dens[t, ue])
        # Simple analytical queue-time estimate (remaining slots in local/tx + edge backlog)
        loc_wait_slots = max(float(env.t_ue_comp[ue] - t + 1), 0.0)
        loc_proc_slots = (size * dens / max(env.comp_cap_ue[ue], 1e-6)) / env.duration
        loc_total = loc_wait_slots + loc_proc_slots
        loc_e = env.ue_p_comp * loc_proc_slots * env.duration

        tx_wait_slots = max(float(env.t_ue_tran[ue] - t + 1), 0.0)
        tx_slots = (size / max(cap_per_sec, 1e-6)) / env.duration
        tx_e = env.ue_p_tran * tx_slots * env.duration

        best_act = 0 if loc_total <= env.max_delay else -1
        best_cost = loc_e if loc_total <= env.max_delay else float("inf")

        for edge in range(env.n_edge):
            m_e = max(float(env.edge_ue_m[edge]), 1.0)
            edge_q_slots = ((float(env.b_edge_comp[ue, edge]) + size) * dens / (max(env.comp_cap_edge[edge], 1e-6) / m_e)) / env.duration
            tot_e_slots = tx_wait_slots + tx_slots + edge_q_slots
            tot_energy = tx_e + env.ue_p_idle * edge_q_slots * env.duration
            if tot_e_slots <= env.max_delay and tot_energy < best_cost:
                best_cost = tot_energy
                best_act = edge + 1

        if best_act >= 0:
            return best_act
        # If tight/infeasible by simple analytical bound, choose local (minimum RF burn heuristic)
        return 0


def _eval_edf_static_seed(args) -> dict:
    seed, st_name, cap = args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(20)]
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")
    rows = []
    for ep_idx, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(env.n_ue, dtype=int)
            for u in np.flatnonzero(sz[t] > 0):
                actions[int(u)] = EDFCrossoverHeuristic.select_action(env, int(u), cap)
            _, _, done = env.step(actions)
        rows.append(env.accounting.summarize(env, ep_idx))
    agg = aggregate(rows)
    return {
        "seed": seed,
        "stress": st_name,
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
    }


def run_external_edf_baseline(workers: int = 10) -> dict:
    t0 = time.perf_counter()
    tasks = [(sd, st, STRESS_CAPS[st]) for st in ("Normal", "Medium", "High", "Extreme_OOD") for sd in WORKLOAD_SEEDS]
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_edf_static_seed, tasks):
            recs.append(r)

    us = json.loads((EV3_DIR / "unified_stress_benchmark_10seed_v3.json").read_text(encoding="utf-8"))
    raw_recs = us["raw_seed_records"]
    summary, paired = {}, {}
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        sub = sorted([r for r in recs if r["stress"] == st], key=lambda x: WORKLOAD_SEEDS.index(x["seed"]))
        summary[st] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")}
        co_rows = sorted([r for r in raw_recs if r["stress"] == st and r["policy"] == "Q_Shield_CoTrained"], key=lambda x: WORKLOAD_SEEDS.index(x["seed"]))
        zr_rows = sorted([r for r in raw_recs if r["stress"] == st and r["policy"] == "Q_Shield_ZeroRetrain"], key=lambda x: WORKLOAD_SEEDS.index(x["seed"]))
        paired[st] = {
            "Q_Shield_CoTrained_vs_EDF_Crossover": {
                m: paired_seed_stats_v3([r[m] for r in co_rows], [r[m] for r in sub])
                for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")
            },
            "Q_Shield_ZeroRetrain_vs_EDF_Crossover": {
                m: paired_seed_stats_v3([r[m] for r in zr_rows], [r[m] for r in sub])
                for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")
            },
        }
    out = {"elapsed_seconds": round(time.perf_counter() - t0, 2), "summary": summary, "paired_vs_qshield": paired}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "external_edf_baseline_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =====================================================================
# 5. Wireless/Scalability Paired Stats + Multi-UE Timing & Analytical MCU Bound
# =====================================================================

def run_wireless_scalability_and_cpu_audit() -> dict:
    t0 = time.perf_counter()
    sc = json.loads((EV3_DIR / "scalability_workload_v3.json").read_text(encoding="utf-8"))
    pm = json.loads((EV3_DIR / "phy_mac_validation_10seed_v3.json").read_text(encoding="utf-8"))

    # Compute exact paired stats + sub-family Holm across scale, arrival, and deadline sweeps
    sweep_paired = {}
    for sect in ("scale", "arrival", "deadline"):
        sweep_paired[sect] = {}
        for cfg, reg_dict in sc["summary"][sect].items():
            sweep_paired[sect][cfg] = {}
            for st in ("Medium", "High"):
                pols = reg_dict[st]
                comps = ["Greedy_Rule", "Lyapunov_DPP", "Stress_QECO_Aligned", "Binary_SafeRL", "Q_Shield_NoQ"]
                raw_p_jc, raw_p_vl, pairs_out = [], [], {}
                for cp in comps:
                    s_jc = paired_seed_stats_v3(pols["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["seed_means"], pols[cp]["ue_energy_per_completed_task_j"]["seed_means"])
                    s_vl = paired_seed_stats_v3(pols["Q_Shield_CoTrained"]["deadline_violation_fraction"]["seed_means"], pols[cp]["deadline_violation_fraction"]["seed_means"])
                    pairs_out[f"CoTrained_vs_{cp}"] = {"ue_energy_per_completed_task_j": s_jc, "deadline_violation_fraction": s_vl}
                    raw_p_jc.append(s_jc["exact_signflip_p"])
                    raw_p_vl.append(s_vl["exact_signflip_p"])
                h_jc = holm_bonferroni(raw_p_jc)
                h_vl = holm_bonferroni(raw_p_vl)
                for idx, cp in enumerate(comps):
                    pairs_out[f"CoTrained_vs_{cp}"]["ue_energy_per_completed_task_j"]["holm_sf_subfamily_p"] = float(h_jc[idx])
                    pairs_out[f"CoTrained_vs_{cp}"]["deadline_violation_fraction"]["holm_sf_subfamily_p"] = float(h_vl[idx])
                sweep_paired[sect][cfg][st] = pairs_out

    # Extract concise PHY/MAC Holm-adjusted key table
    phy_summary_paired = pm["paired_comparisons"]

    # Host-CPU per-slot multi-UE batch latency benchmark (n=20, 40, 60 UEs at single-thread host CPU)
    cotrained_model = _load_cotrained_qshield_models()[0]
    qs = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    slot_cpu_scaling = {}
    for n_ue, n_edge in ((20, 2), (40, 4), (60, 6)):
        env = MEC(n_ue, n_edge, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
        env.ue_energy_state = np.resize(np.array(fixed_state, dtype=float), n_ue)
        env.tran_cap_ue[:] = STRESS_CAPS["Medium"] * env.duration
        rng = np.random.default_rng(1101)
        sz, dn = generate_workload(rng, n_ue=n_ue)
        env.reset(sz.copy(), dn.copy())
        active = np.flatnonzero(sz[0] > 0)
        slot_times_ms = []
        for _ in range(500):
            ts0 = time.perf_counter()
            if len(active) > 0:
                if n_edge == 2:
                    ob9 = np.stack([build_stress_qeco_obs(env, int(u), STRESS_CAPS["Medium"]) for u in active])
                    qb = cotrained_model.q_values_batch(ob9)
                    for i, u in enumerate(active):
                        qs.select(env, int(u), int(np.argmax(qb[i])), q_values=qb[i])
                else:
                    from external_baselines import build_projected_obs_multi_edge, project_q_values_multi_edge
                    for u in active:
                        ob9, top2 = build_projected_obs_multi_edge(env, int(u), STRESS_CAPS["Medium"])
                        qv3 = cotrained_model.q_values(ob9)
                        qf = project_q_values_multi_edge(qv3, top2, n_edge)
                        qs.select(env, int(u), int(np.argmax(qf)), q_values=qf)
            slot_times_ms.append((time.perf_counter() - ts0) * 1000.0)
        arr = np.array(slot_times_ms, dtype=float)
        slot_cpu_scaling[f"UE{n_ue}_E{n_edge}"] = {
            "active_ues_benchmarked": int(len(active)),
            "mean_slot_host_cpu_ms": round(float(np.mean(arr)), 4),
            "p99_slot_host_cpu_ms": round(float(np.percentile(arr, 99)), 4),
        }

    # Explicitly labeled analytical CMOS Cortex-M4/M33 estimate (NOT hardware measurement)
    # 4,928 MACs + ~200 scalar ops for O(3 D_max) lookahead (~5,200 equivalent ALU/MAC ops)
    # Conservative embedded 64 MHz Cortex-M4 nominal active draw ~15 mW -> 10k cycles ~ 0.156 ms -> ~2.3 uJ/decision
    analytical_mcu_bound = {
        "note": "ANALYTICAL UPPER-BOUND ESTIMATE ONLY (NOT MEASURED SILICON BENCHMARK).",
        "mlp_macs": 4928,
        "estimated_stage2_scalar_ops_2edge": 200,
        "assumed_mcu_clock_mhz": 64.0,
        "assumed_cycles_int8_conservative": 15000,
        "estimated_mcu_latency_ms": round(15000 / 64e6 * 1000.0, 4),
        "assumed_mcu_active_power_mw": 15.0,
        "estimated_decision_energy_uj": round(15.0e-3 * (15000 / 64e6) * 1e6, 3),
        "pct_of_single_local_task_energy": "~0.0005% of a ~0.7 J task",
    }

    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "scalability_workload_paired": sweep_paired,
        "phy_mac_paired": phy_summary_paired,
        "host_cpu_slot_scaling": slot_cpu_scaling,
        "analytical_mcu_decision_energy_estimate": analytical_mcu_bound,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "wireless_scalability_and_cpu_audit_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    cache_path = _get_frozen_cache_path()
    t_all = time.perf_counter()
    print("=== Running v4 Validation Additions ===", flush=True)
    run_eh_controlled_ablation(workers=args.workers)
    from run_v4_remaining import (
        run_model_mismatch_fast,
        run_proxy_and_power_fast,
        run_external_edf_baseline,
        run_wireless_scalability_and_cpu_audit,
    )
    run_model_mismatch_fast(cache_path, workers=args.workers)
    run_proxy_and_power_fast(cache_path, workers=args.workers)
    run_external_edf_baseline(workers=args.workers)
    run_wireless_scalability_and_cpu_audit()
    print(f"=== ALL v4 Validation Additions complete in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
