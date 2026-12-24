"""Fast batched Stages 2-5 of v4 validation additions (after Stage 1 EH ablation)."""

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
from analytic_operating_region import tx_only_breakeven_capacity
from external_baselines import BinarySafeRLShield, project_q_values_multi_edge
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from run_unified_stress_suite import (
    STRESS_CAPS,
    WORKLOAD_SEEDS,
    _build_dynamic_traffic_traces,
    _load_cotrained_qshield_models,
    _load_frozen_from_cache,
)
from shielded_qeco_trainer import DEFAULT_GAMMA_IN, make_cotrained_shield, make_zeroretrain_shield
from stats_v3 import holm_bonferroni, paired_seed_stats_v3, seed_stats_v3
from stress_qeco_trainer import FastDuelingMLP, build_stress_qeco_obs, generate_workload


def _get_frozen_cache_path() -> Path:
    for d in (EV3_DIR, PUB_DIR / "evidence_v2", OUT_DIR):
        cand = d / "_frozen_qeco_20ue_cache.npz"
        if cand.exists():
            return cand
    raise FileNotFoundError("_frozen_qeco_20ue_cache.npz not found")


def _load_stress_qeco_aligned_models() -> list[FastDuelingMLP]:
    ckpt_root = ROOT / "stress_qeco_aligned_checkpoints"
    return [FastDuelingMLP.load_npz(sd / "stress_qeco_aligned.npz") for sd in sorted(ckpt_root.glob("seed_*")) if (sd / "stress_qeco_aligned.npz").exists()]


def _copy_q_list(q_obj: queue.Queue) -> queue.Queue:
    nq = queue.Queue()
    with q_obj.mutex:
        for item in q_obj.queue:
            nq.put(dict(item))
    return nq


def _make_snapshot(env: MEC, fixed_state: np.ndarray) -> dict:
    return {
        "local_process_task": [dict(x) for x in env.local_process_task],
        "ue_computation_queue": [_copy_q_list(q) for q in env.ue_computation_queue],
        "local_transmit_task": [dict(x) for x in env.local_transmit_task],
        "ue_transmission_queue": [_copy_q_list(q) for q in env.ue_transmission_queue],
        "edge_process_task": [[dict(x) for x in row] for row in env.edge_process_task],
        "edge_computation_queue": [[_copy_q_list(q) for q in row] for row in env.edge_computation_queue],
        "edge_ue_m": env.edge_ue_m.copy(),
        "edge_ue_m_observe": env.edge_ue_m_observe.copy(),
        "t_ue_comp": env.t_ue_comp.copy(),
        "t_ue_tran": env.t_ue_tran.copy(),
        "b_edge_comp": env.b_edge_comp.copy(),
        "ue_energy_state": fixed_state,
        "accounting": SimpleNamespace(
            predicted_local_finish=env.accounting.predicted_local_finish.copy(),
            predicted_tx_finish=env.accounting.predicted_tx_finish.copy(),
        ),
    }


def _eval_mismatch_batch_worker(args) -> list[dict]:
    seed_idx, seed, stress_name, cap, pol_name, scenarios, cache_str, n_ep = args
    fixed_state = np.array(json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"], dtype=float)
    rng = np.random.default_rng(seed)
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

    orig_c_edge = env.comp_cap_edge.copy()
    orig_p_comp = float(env.ue_p_comp)
    orig_p_tran = float(env.ue_p_tran)

    out_rows = []
    for mm_type, mm_val, label in scenarios:
        edge_cap_scale = float(mm_val) if mm_type == "edge_cap_scale" else 1.0
        p_tx_scale, p_loc_scale = (float(mm_val[0]), float(mm_val[1])) if mm_type == "power_scale" else (1.0, 1.0)
        m_delta = int(mm_val) if mm_type == "concurrency_delta" else 0
        stale_slots = int(mm_val) if mm_type == "stale_queue_slots" else 0

        rows = []
        for ep_idx, (sz, dn) in enumerate(workloads):
            env.reset(sz.copy(), dn.copy())
            if frozen_policies is not None:
                for p in frozen_policies:
                    p.reset_lstm()
            qs_zero.reset_episode()
            qs_co.reset_episode()
            greedy_sel.reset_episode()
            bsafe.reset_episode()
            history = []
            done = False
            while not done:
                t = env.time_count
                actions = np.zeros(env.n_ue, dtype=int)
                active = np.flatnonzero(sz[t] > 0)

                if stale_slots > 0:
                    history.append(_make_snapshot(env, fixed_state))
                    snap_obs = history[max(0, len(history) - 1 - stale_slots)]
                    obs_env = SimpleNamespace(
                        time_count=t, arrive_task_size=env.arrive_task_size, arrive_task_dens=env.arrive_task_dens,
                        n_ue=env.n_ue, n_edge=env.n_edge, n_actions=env.n_actions, max_delay=env.max_delay,
                        duration=env.duration, comp_cap_ue=env.comp_cap_ue, comp_cap_edge=orig_c_edge,
                        tran_cap_ue=env.tran_cap_ue, ue_p_comp=orig_p_comp, ue_p_tran=orig_p_tran, ue_p_idle=env.ue_p_idle,
                        **snap_obs,
                    )
                else:
                    obs_env = env
                    # Temporarily inject parameter mismatch ONLY during action selection
                    env.comp_cap_edge[:] = orig_c_edge * edge_cap_scale
                    env.ue_p_comp = orig_p_comp * p_loc_scale
                    env.ue_p_tran = orig_p_tran * p_tx_scale
                    orig_m = env.edge_ue_m.copy()
                    orig_m_obs = env.edge_ue_m_observe.copy()
                    if m_delta != 0:
                        env.edge_ue_m[:] = np.clip(orig_m + m_delta, 0.0, float(env.n_ue))
                        env.edge_ue_m_observe[:] = np.clip(orig_m_obs + m_delta, 0.0, float(env.n_ue))

                if len(active) > 0:
                    if pol_name == "Greedy_Rule":
                        for u in active:
                            actions[int(u)], _ = greedy_sel.select(obs_env, int(u), 0, q_values=None)
                    elif pol_name == "Q_Shield_ZeroRetrain":
                        for u in active:
                            u = int(u)
                            ob_u = np.array([sz[t, u], obs_env.t_ue_comp[u] - t + 1, obs_env.t_ue_tran[u] - t + 1, obs_env.b_edge_comp[u, 0], obs_env.b_edge_comp[u, 1], obs_env.ue_energy_state[u]], dtype=float)
                            qv = frozen_policies[u].q_values(ob_u)
                            actions[u], _ = qs_zero.select(obs_env, u, int(np.argmax(qv)), q_values=qv)
                    else:
                        mdl = cotrained_model if pol_name == "Q_Shield_CoTrained" else aligned_model
                        ob9 = np.stack([build_stress_qeco_obs(obs_env, int(u), cap) for u in active])
                        qb = mdl.q_values_batch(ob9)
                        for i, u in enumerate(active):
                            u = int(u)
                            a0 = int(np.argmax(qb[i]))
                            if pol_name == "Q_Shield_CoTrained":
                                actions[u], _ = qs_co.select(obs_env, u, a0, q_values=qb[i])
                            else:
                                actions[u] = bsafe.select(obs_env, u, qb[i])

                if stale_slots == 0:
                    env.comp_cap_edge[:] = orig_c_edge
                    env.ue_p_comp = orig_p_comp
                    env.ue_p_tran = orig_p_tran
                    if m_delta != 0:
                        env.edge_ue_m[:] = orig_m
                        env.edge_ue_m_observe[:] = orig_m_obs

                _, lstm, done = env.step(actions)
                if frozen_policies is not None:
                    for u, p in enumerate(frozen_policies):
                        p.update_lstm(lstm[u])
            rows.append(env.accounting.summarize(env, ep_idx))

        agg = aggregate(rows)
        out_rows.append({
            "seed": seed, "stress": stress_name, "policy": pol_name,
            "mismatch_type": mm_type, "mismatch_label": label,
            "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
            "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
            "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
        })
    return out_rows


def run_model_mismatch_fast(cache_path: Path, workers: int = 10) -> dict:
    t0 = time.perf_counter()
    unique_scenarios = [
        ("baseline", "nominal", "Nominal"),
        ("edge_cap_scale", 0.50, "0.50x"),
        ("edge_cap_scale", 0.75, "0.75x"),
        ("edge_cap_scale", 1.25, "1.25x"),
        ("edge_cap_scale", 1.50, "1.50x"),
        ("power_scale", (0.75, 1.25), "Ptx-25%_Ploc+25%"),
        ("power_scale", (1.25, 0.75), "Ptx+25%_Ploc-25%"),
        ("concurrency_delta", -2, "-2"),
        ("concurrency_delta", 2, "+2"),
        ("concurrency_delta", 4, "+4"),
        ("stale_queue_slots", 1, "1_slot"),
        ("stale_queue_slots", 2, "2_slots"),
        ("stale_queue_slots", 3, "3_slots"),
    ]
    policies = ["Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Greedy_Rule", "Binary_SafeRL"]
    tasks = []
    for st in ("Medium", "High"):
        cap = STRESS_CAPS[st]
        for pol in policies:
            for si, sd in enumerate(WORKLOAD_SEEDS):
                tasks.append((si, sd, st, cap, pol, unique_scenarios, str(cache_path), 10))

    print(f"[Model Mismatch Fast] Running {len(tasks)} batched workers x {len(unique_scenarios)} scenarios (10 ep/seed)...", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_mismatch_batch_worker, tasks):
            recs.extend(res)

    # Re-index into the 4 clean mismatch families (sharing Nominal baseline)
    fam_map = {
        "edge_cap_scale": [("baseline", "Nominal", "1.00x"), ("edge_cap_scale", "0.50x", "0.50x"), ("edge_cap_scale", "0.75x", "0.75x"), ("edge_cap_scale", "1.25x", "1.25x"), ("edge_cap_scale", "1.50x", "1.50x")],
        "power_scale": [("baseline", "Nominal", "Nominal"), ("power_scale", "Ptx-25%_Ploc+25%", "Ptx-25%_Ploc+25%"), ("power_scale", "Ptx+25%_Ploc-25%", "Ptx+25%_Ploc-25%")],
        "concurrency_delta": [("concurrency_delta", "-2", "-2"), ("baseline", "Nominal", "0"), ("concurrency_delta", "+2", "+2"), ("concurrency_delta", "+4", "+4")],
        "stale_queue_slots": [("baseline", "Nominal", "0_slots"), ("stale_queue_slots", "1_slot", "1_slot"), ("stale_queue_slots", "2_slots", "2_slots"), ("stale_queue_slots", "3_slots", "3_slots")],
    }
    summary = {}
    for fam, items in fam_map.items():
        summary[fam] = {}
        for src_type, src_lbl, dst_lbl in items:
            summary[fam][dst_lbl] = {}
            for st in ("Medium", "High"):
                summary[fam][dst_lbl][st] = {}
                for pol in policies:
                    sub = sorted(
                        [r for r in recs if r["mismatch_type"] == src_type and r["mismatch_label"] == src_lbl and r["stress"] == st and r["policy"] == pol],
                        key=lambda x: WORKLOAD_SEEDS.index(x["seed"]),
                    )
                    summary[fam][dst_lbl][st][pol] = {
                        m: seed_stats_v3([r[m] for r in sub])
                        for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")
                    }

    out = {"elapsed_seconds": round(time.perf_counter() - t0, 2), "episodes_per_seed": 10, "summary": summary}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "model_mismatch_robustness_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _eval_alpha_batch_worker(args) -> list[dict]:
    seed_idx, seed, pol_name, trace_specs, cache_str, n_ep = args
    fixed_state = np.array(json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"], dtype=float)
    rng = np.random.default_rng(seed)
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
    est = OnlineCapacityEstimator(n_ue=env.n_ue, initial_capacity=Config.UE_TRAN_CAP, alpha_down=0.50, alpha_up=0.25, beta_innovation=0.40)

    out_rows = []
    for trace_name, alpha_val, cap_series in trace_specs:
        rows = []
        g_slot = 0
        for ep_idx, (sz, dn) in enumerate(workloads):
            env.reset(sz.copy(), dn.copy())
            if frozen_policies is not None:
                for p in frozen_policies:
                    p.reset_lstm()
            qs_zero.reset_episode()
            qs_co.reset_episode()
            greedy_sel.reset_episode()
            bsafe.reset_episode()
            est.reset()
            done = False
            while not done:
                t = env.time_count
                env.tran_cap_ue[:] = float(cap_series[g_slot % len(cap_series)]) * env.duration
                actions = np.zeros(env.n_ue, dtype=int)
                active = np.flatnonzero(sz[t] > 0)
                if len(active) > 0:
                    if pol_name == "Greedy_Rule_EWMA":
                        for u in active:
                            c_in = est.get_capacity(int(u))
                            actions[int(u)], _ = greedy_sel.select(env, int(u), 0, q_values=None, capacity_override_per_sec=c_in)
                    elif pol_name == "Q_Shield_ZeroRetrain_EWMA":
                        for u in active:
                            u = int(u)
                            c_in = est.get_capacity(u)
                            inn_u = est.get_innovation(u)
                            ob_u = np.array([sz[t, u], env.t_ue_comp[u] - t + 1, env.t_ue_tran[u] - t + 1, env.b_edge_comp[u, 0], env.b_edge_comp[u, 1], env.ue_energy_state[u]], dtype=float)
                            qv = frozen_policies[u].q_values(ob_u)
                            actions[u], _ = qs_zero.select(env, u, int(np.argmax(qv)), q_values=qv, capacity_override_per_sec=c_in, capacity_innovation=inn_u)
                    else:
                        mdl = cotrained_model if pol_name == "Q_Shield_CoTrained_EWMA" else aligned_model
                        ob9 = np.stack([build_stress_qeco_obs(env, int(u), est.get_capacity(int(u))) for u in active])
                        qb = mdl.q_values_batch(ob9)
                        for i, u in enumerate(active):
                            u = int(u)
                            c_in = est.get_capacity(u)
                            inn_u = est.get_innovation(u)
                            a0 = int(np.argmax(qb[i]))
                            if pol_name == "Stress_Aligned_EWMA":
                                actions[u] = a0
                            elif pol_name == "Binary_SafeRL_EWMA":
                                actions[u] = bsafe.select(env, u, qb[i], capacity_override_per_sec=c_in)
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
        out_rows.append({
            "seed": seed, "trace": trace_name, "alpha": float(alpha_val), "policy": pol_name,
            "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
            "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
            "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
        })
    return out_rows


def _eval_power_batch_worker(args) -> list[dict]:
    seed_idx, seed, pol_name, configs, cache_str, n_ep = args
    fixed_state = np.array(json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"], dtype=float)
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_ep)]

    frozen_policies = _load_frozen_from_cache(Path(cache_str)) if pol_name == "Q_Shield_ZeroRetrain" else None
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10] if pol_name == "Q_Shield_CoTrained" else None
    aligned_model = _load_stress_qeco_aligned_models()[seed_idx % 10] if pol_name == "Stress_QECO_Aligned" else None

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    greedy_sel = QShieldSelector(use_q_guidance=False, use_stress_gate=False, use_waste_fallback=False, lambda_edge_balance=0.06, lambda_slack=0.0)

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")

    out_rows = []
    for pname, pl, pt, st_name, cap in configs:
        env.ue_p_comp = float(pl)
        env.ue_p_tran = float(pt)
        env.tran_cap_ue[:] = cap * env.duration
        rows = []
        for ep_idx, (sz, dn) in enumerate(workloads):
            env.reset(sz.copy(), dn.copy())
            if frozen_policies is not None:
                for p in frozen_policies:
                    p.reset_lstm()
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
        out_rows.append({
            "seed": seed, "profile": pname, "stress": st_name, "policy": pol_name,
            "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
            "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        })
    return out_rows


def run_proxy_and_power_fast(cache_path: Path, workers: int = 10) -> dict:
    t0 = time.perf_counter()
    df = pd.read_csv(ROOT / "network_stress_profiles" / "abnormal_window_assignments.csv")
    val_df = df[df["frozen_split"] == "validation"]
    a_val = val_df[val_df["source_dataset"] == "a_day1"]["offered_load_multiplier"].to_numpy(dtype=float)
    s_val = val_df[val_df["source_dataset"] == "s_day1"]["offered_load_multiplier"].to_numpy(dtype=float)

    def make_alpha_trace(m_series: np.ndarray, alpha_val: float, total_slots: int = 1000) -> np.ndarray:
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
    trace_specs = [(tr_n, al, make_alpha_trace(m_arr, al)) for tr_n, m_arr in (("a_day1_burst", a_val), ("s_day1_burst", s_val)) for al in alphas]
    alpha_pols = ["Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "Stress_Aligned_EWMA", "Greedy_Rule_EWMA", "Binary_SafeRL_EWMA"]
    a_tasks = [(si, sd, pol, trace_specs, str(cache_path), 10) for pol in alpha_pols for si, sd in enumerate(WORKLOAD_SEEDS)]
    print(f"[Proxy Alpha Sweep Fast] Running {len(a_tasks)} workers...", flush=True)
    a_recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_alpha_batch_worker, a_tasks):
            a_recs.extend(res)

    alpha_summary = {}
    for tr_name in ("a_day1_burst", "s_day1_burst"):
        alpha_summary[tr_name] = {}
        for al in alphas:
            k_al = f"alpha_{al:.3f}"
            alpha_summary[tr_name][k_al] = {}
            for pol in alpha_pols:
                sub = sorted([r for r in a_recs if r["trace"] == tr_name and abs(r["alpha"] - al) < 1e-6 and r["policy"] == pol], key=lambda x: WORKLOAD_SEEDS.index(x["seed"]))
                alpha_summary[tr_name][k_al][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")}

    pwr_profiles = [("LowTX_EdgeFriendly", 2.5, 1.2), ("Baseline_QECO", 2.0, 2.3), ("HighTX_PowerAmp", 1.5, 3.5)]
    pwr_cfgs = [(pname, pl, pt, st, STRESS_CAPS[st]) for pname, pl, pt in pwr_profiles for st in ("Normal", "Medium", "High")]
    pwr_pols = ["Always_Local", "Stress_QECO_Aligned", "Greedy_Rule", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained"]
    p_tasks = [(si, sd, pol, pwr_cfgs, str(cache_path), 10) for pol in pwr_pols for si, sd in enumerate(WORKLOAD_SEEDS)]
    print(f"[Power Profile Fast] Running {len(p_tasks)} workers...", flush=True)
    p_recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_power_batch_worker, p_tasks):
            p_recs.extend(res)

    pwr_summary = {}
    for pname, pl, pt in pwr_profiles:
        pwr_summary[pname] = {"p_loc": pl, "p_tx": pt, "analytic_cx_d_mid": round(tx_only_breakeven_capacity(p_tx=pt, p_local=pl, c_local=Config.UE_COMP_CAP, density=0.297), 3), "tiers": {}}
        for st in ("Normal", "Medium", "High"):
            pwr_summary[pname]["tiers"][st] = {}
            for pol in pwr_pols:
                sub = sorted([r for r in p_recs if r["profile"] == pname and r["stress"] == st and r["policy"] == pol], key=lambda x: WORKLOAD_SEEDS.index(x["seed"]))
                pwr_summary[pname]["tiers"][st][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction")}

    out = {"elapsed_seconds": round(time.perf_counter() - t0, 2), "episodes_per_seed": 10, "alpha_sweep": alpha_summary, "power_profile_sweep": pwr_summary}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "proxy_and_power_sensitivity_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


class EDFCrossoverHeuristic:
    """Zero-shared-code classical heuristic: analytical queuing + energy crossover."""

    @staticmethod
    def select_action(env: MEC, ue: int, cap_per_sec: float) -> int:
        t = env.time_count
        size = float(env.arrive_task_size[t, ue])
        if size <= 0:
            return 0
        dens = float(env.arrive_task_dens[t, ue])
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
        return best_act if best_act >= 0 else 0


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
        "seed": seed, "stress": st_name,
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
    }


def _eval_edf_dynamic_seed(args) -> dict:
    seed, tr_name, cap_series = args
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(20)]
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")
    rows = []
    g_slot = 0
    for ep_idx, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        done = False
        while not done:
            t = env.time_count
            cap = float(cap_series[g_slot % len(cap_series)])
            env.tran_cap_ue[:] = cap * env.duration
            actions = np.zeros(env.n_ue, dtype=int)
            for u in np.flatnonzero(sz[t] > 0):
                actions[int(u)] = EDFCrossoverHeuristic.select_action(env, int(u), cap)
            _, _, done = env.step(actions)
            g_slot += 1
        rows.append(env.accounting.summarize(env, ep_idx))
    agg = aggregate(rows)
    return {
        "seed": seed, "trace": tr_name,
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
    }


def run_external_edf_baseline(workers: int = 10) -> dict:
    t0 = time.perf_counter()
    tasks = [(sd, st, STRESS_CAPS[st]) for st in ("Normal", "Medium", "High", "Extreme_OOD") for sd in WORKLOAD_SEEDS]
    dyn_traces = _build_dynamic_traffic_traces()["traces"]
    dyn_traces["R1_StepDrop"] = np.concatenate([np.full(40, 14.0), np.full(35, STRESS_CAPS["High"]), np.full(35, 14.0)] * 20)[: 20 * Config.N_TIME]
    r3_cycle = np.concatenate([np.full(15, 14.0), np.full(15, 5.0), np.full(15, 11.0), np.full(15, 4.5), np.full(15, 13.0), np.full(15, 6.0)])
    dyn_traces["R3_AdversarialOsc"] = np.tile(r3_cycle, 25)[: 20 * Config.N_TIME]
    dyn_tasks = [(sd, tn, ts) for tn, ts in dyn_traces.items() for sd in WORKLOAD_SEEDS]

    print(f"[External EDF Baseline] Running {len(tasks)} static + {len(dyn_tasks)} dynamic tasks...", flush=True)
    recs, dyn_recs = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_edf_static_seed, tasks):
            recs.append(r)
        for r in pool.map(_eval_edf_dynamic_seed, dyn_tasks):
            dyn_recs.append(r)

    us = json.loads((EV3_DIR / "unified_stress_benchmark_10seed_v3.json").read_text(encoding="utf-8"))
    dyn_v3 = json.loads((EV3_DIR / "dynamic_traffic_trace_10seed_v3.json").read_text(encoding="utf-8"))
    raw_recs = us["raw_seed_records"]
    summary, paired, dyn_summary, dyn_paired = {}, {}, {}, {}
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
    for tn in dyn_traces:
        sub = sorted([r for r in dyn_recs if r["trace"] == tn], key=lambda x: WORKLOAD_SEEDS.index(x["seed"]))
        dyn_summary[tn] = {m: seed_stats_v3([r[m] for r in sub]) for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")}
        dyn_paired[tn] = {
            "Q_Shield_CoTrained_Oracle_vs_EDF_Crossover": {
                m: paired_seed_stats_v3(dyn_v3["summary"][tn]["Q_Shield_CoTrained_Oracle"][m]["seed_means"], [r[m] for r in sub])
                for m in ("ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")
            },
        }
    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "summary": summary, "paired_vs_qshield": paired,
        "dynamic_summary": dyn_summary, "dynamic_paired_vs_qshield": dyn_paired,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "external_edf_baseline_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_wireless_scalability_and_cpu_audit() -> dict:
    t0 = time.perf_counter()
    sc = json.loads((EV3_DIR / "scalability_workload_v3.json").read_text(encoding="utf-8"))
    pm = json.loads((EV3_DIR / "phy_mac_validation_10seed_v3.json").read_text(encoding="utf-8"))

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

    cotrained_model = _load_cotrained_qshield_models()[0]
    qs = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    fixed_state = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    slot_cpu_scaling = {}
    for n_ue, n_edge in ((20, 2), (40, 4), (60, 6)):
        env = MEC(n_ue, n_edge, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
        env.ue_energy_state = np.resize(np.array(fixed_state, dtype=float), n_ue)
        env.tran_cap_ue[:] = STRESS_CAPS["Medium"] * env.duration
        env.accounting = EpisodeAccounting("power_time_v1")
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
                    for u in active:
                        qf = project_q_values_multi_edge(cotrained_model, env, int(u), STRESS_CAPS["Medium"])
                        qs.select(env, int(u), int(np.argmax(qf)), q_values=qf)
            slot_times_ms.append((time.perf_counter() - ts0) * 1000.0)
        arr = np.array(slot_times_ms, dtype=float)
        slot_cpu_scaling[f"UE{n_ue}_E{n_edge}"] = {
            "active_ues_benchmarked": int(len(active)),
            "mean_slot_host_cpu_ms": round(float(np.mean(arr)), 4),
            "p99_slot_host_cpu_ms": round(float(np.percentile(arr, 99)), 4),
        }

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
        "phy_mac_paired": pm["paired_comparisons"],
        "host_cpu_slot_scaling": slot_cpu_scaling,
        "analytical_mcu_decision_energy_estimate": analytical_mcu_bound,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "wireless_scalability_and_cpu_audit_v4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cache_path = _get_frozen_cache_path()
    if args.smoke:
        print("=== Smoke-testing all worker functions (1 seed x 1 ep) ===", flush=True)
        _eval_mismatch_batch_worker((0, 1101, "Medium", STRESS_CAPS["Medium"], "Q_Shield_ZeroRetrain", [("baseline", "nominal", "Nominal"), ("stale_queue_slots", 1, "1_slot")], str(cache_path), 1))
        _eval_mismatch_batch_worker((0, 1101, "Medium", STRESS_CAPS["Medium"], "Binary_SafeRL", [("edge_cap_scale", 0.50, "0.50x")], str(cache_path), 1))
        _eval_alpha_batch_worker((0, 1101, "Q_Shield_ZeroRetrain_EWMA", [("a_day1_burst", 0.5, np.full(110, 8.5))], str(cache_path), 1))
        _eval_alpha_batch_worker((0, 1101, "Binary_SafeRL_EWMA", [("a_day1_burst", 0.5, np.full(110, 8.5))], str(cache_path), 1))
        _eval_power_batch_worker((0, 1101, "Q_Shield_ZeroRetrain", [("Baseline_QECO", 2.0, 2.3, "Medium", STRESS_CAPS["Medium"])], str(cache_path), 1))
        _eval_edf_static_seed((1101, "Medium", STRESS_CAPS["Medium"]))
        _eval_edf_dynamic_seed((1101, "R1_StepDrop", np.full(110, 8.5)))
        run_wireless_scalability_and_cpu_audit()
        print("=== SMOKE TEST PASS ===", flush=True)
        return
    t_all = time.perf_counter()
    if not (OUT_DIR / "model_mismatch_robustness_v4.json").exists():
        run_model_mismatch_fast(cache_path, workers=args.workers)
    else:
        print("[Skip] model_mismatch_robustness_v4.json already exists.", flush=True)
    if not (OUT_DIR / "proxy_and_power_sensitivity_v4.json").exists():
        run_proxy_and_power_fast(cache_path, workers=args.workers)
    if not (OUT_DIR / "external_edf_baseline_v4.json").exists():
        run_external_edf_baseline(workers=args.workers)
    run_wireless_scalability_and_cpu_audit()
    print(f"=== Fast Stages 2-5 complete in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
