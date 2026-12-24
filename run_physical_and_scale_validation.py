"""Physical-fidelity (Branch A2 & B2), scalability/heterogeneity, and footprint suite.

Writes exclusively to `publication/evidence_v3/`:
1. `phy_mac_validation_10seed_v3.json`: Branch A2 stochastic 5.2 GHz wireless PHY/MAC
   + bounded ARQ + beacon-drop sweep + F5_Branch_A2_PHY_MAC paired stats.
2. `nonideal_eh_sensitivity_v3.json`: Branch B2 NonIdealBatteryV3 (R_int, voltage sag,
   3.0 V cutoff, MPPT=0.85) + synthetic 10%/2% indoor-attenuated irradiance sensitivity
   (72h ENO + 10-seed 16-window tight-reserve) + F6_Branch_B2_NonIdeal_EH paired stats.
3. `scalability_workload_v3.json`: (N_UE, N_edge), arrival p, and deadline D_max sweeps.
4. `compute_footprint_audit.json`: Exact parameter/MAC/byte counts + N=10,000 host-CPU
   float32 latency benchmarks.
5. Applies `F7_Global_FDR` across all paired blocks in `publication/evidence_v3/`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Config import Config
from MEC_Env import MEC
from accounting import EpisodeAccounting, aggregate
from analytic_operating_region import eno_duty_cycle_threshold
from eh_extension_v2.battery_v2 import BatteryAccountV2, BatteryConfigV2
from eh_extension_v2.time_mapping import ZeroOrderHoldMapping
from eh_extension_v2.uclm_trace_v2 import load_uclm_trace_v2
from eh_extension_v3.eh_v3_pipeline import (
    EH_SEEDS,
    build_eh_obs,
    select_stratified_test_windows,
)
from external_baselines import (
    BinarySafeRLShield,
    LyapunovDPPController,
    project_q_values_multi_edge,
)
from phy_mac_channel import (
    PHY_INTERFERENCE_TIERS_DBM,
    StochasticIndustrialPhyMac,
    dynamic_i_ext_from_multiplier,
    step_mec_phy_mac,
)
from publication.stats_v3 import (
    adjust_family_blocks,
    finalize_global_fdr_v3,
    paired_seed_stats_v3,
    seed_stats_v3,
)
from q_shield_selector import OnlineCapacityEstimator, QShieldSelector
from run_unified_stress_suite import (
    STRESS_CAPS,
    WORKLOAD_SEEDS,
    _load_cotrained_qshield_models,
    _load_frozen_from_cache,
)
from shielded_qeco_trainer import DEFAULT_GAMMA_IN, make_cotrained_shield, make_zeroretrain_shield
from stress_qeco_trainer import STRESS_QECO_FEATURES, FastDuelingMLP, build_stress_qeco_obs, generate_workload

OUT_DIR = ROOT / "publication" / "evidence_v3"


def _get_frozen_cache_v3() -> Path:
    v2_cache = ROOT / "publication" / "evidence_v2" / "_frozen_qeco_20ue_cache.npz"
    if v2_cache.exists():
        return v2_cache
    v3_cache = OUT_DIR / "_frozen_qeco_20ue_cache.npz"
    if v3_cache.exists():
        return v3_cache
    from fast_qeco_inference import load_frozen_qeco_policies

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    policies = load_frozen_qeco_policies(ROOT)
    payload = {}
    for u, p in enumerate(policies):
        for k in ("lstm_kernel", "lstm_bias", "w1", "b1", "w12", "b12", "v_w2", "v_b2", "a_w2", "a_b2"):
            payload[f"u{u}_{k}"] = getattr(p, k)
    np.savez(v3_cache, **payload)
    return v3_cache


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


def _load_fixed_ue_energy_state(n_ue: int = 20) -> list[float]:
    base = json.loads((ROOT / "network_stress_profiles/run_medium/metadata.json").read_text())["ue_energy_state"]
    if n_ue <= len(base):
        return base[:n_ue]
    return [base[i % len(base)] for i in range(n_ue)]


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


def _build_phy_dynamic_m_series(total_slots: int = 2200, slots_per_window: int = 20) -> np.ndarray:
    df = pd.read_csv(ROOT / "network_stress_profiles" / "abnormal_window_assignments.csv")
    val_df = df[df["frozen_split"] == "validation"]
    a_val = val_df[val_df["source_dataset"] == "a_day1"]["offered_load_multiplier"].to_numpy(dtype=float)
    m_seq = []
    idx = 0
    block_idx = 0
    while len(m_seq) < total_slots:
        if block_idx % 3 == 0:
            m_val = 1.0
        else:
            m_val = float(a_val[idx % len(a_val)])
            idx += 1
        m_seq.extend([m_val] * slots_per_window)
        block_idx += 1
    return np.asarray(m_seq[:total_slots], dtype=float)


# ---------------------------------------------------------------------------
# Branch A2: Stochastic Wireless PHY/MAC + Beacon Drop
# ---------------------------------------------------------------------------

def _eval_phy_mac_seed(args) -> dict:
    seed_idx, seed, tier_name, m_series, policy_name, beacon_drop_prob, n_episodes, cache_path_str = args
    fixed_state = _load_fixed_ue_energy_state(Config.N_UE)
    rng = np.random.default_rng(seed)
    workloads = [generate_workload(rng) for _ in range(n_episodes)]

    frozen_policies = None
    mlp_model = None
    if policy_name in ("Original_QECO", "Q_Shield_ZeroRetrain_EWMA"):
        frozen_policies = _load_frozen_from_cache(Path(cache_path_str))
    elif policy_name in ("Stress_QECO_Aligned_EWMA", "Binary_SafeRL_EWMA"):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif policy_name == "CMDP_DRL_EWMA":
        mlp_model = _load_models_by_dir("cmdp_drl_checkpoints", "cmdp_drl.npz")[seed_idx % 10]
    elif policy_name in ("Q_Shield_CoTrained_EWMA", "Q_Shield_CoTrained_OraclePHY"):
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.ue_energy_state = fixed_state.copy()
    env.accounting = EpisodeAccounting("power_time_v1")

    qs_zero = make_zeroretrain_shield()
    qs_co = make_cotrained_shield()
    lyap_ctrl = LyapunovDPPController(n_ue=Config.N_UE, v_lyap=10.0, beta_z=4.0, eps_dpp=0.05)
    bin_shield = BinarySafeRLShield()

    drop_rng = np.random.default_rng(seed + 77700 + int(round(beacon_drop_prob * 1000)))
    est = OnlineCapacityEstimator(
        n_ue=Config.N_UE,
        initial_capacity=Config.UE_TRAN_CAP,
        beacon_drop_prob=beacon_drop_prob,
        rng=drop_rng,
    )
    channel = StochasticIndustrialPhyMac(n_ue=Config.N_UE, seed=seed + 55500)

    is_oracle_phy = (policy_name == "Q_Shield_CoTrained_OraclePHY")
    rows = []
    sinr_means, cphy_means, per_means = [], [], []
    total_arq_retx, total_arq_drops = 0, 0
    g_slot = 0

    for ep, (sizes, dens) in enumerate(workloads):
        obs, lstm = env.reset(sizes.copy(), dens.copy())
        qs_zero.reset_episode()
        qs_co.reset_episode()
        lyap_ctrl.reset_episode(env.n_ue)
        bin_shield.reset_episode()
        channel.reset_episode(ep_seed=seed * 1000 + ep)
        done = False

        while not done:
            t = env.time_count
            if tier_name == "PHY_Dynamic_Burst":
                i_ext_dbm = dynamic_i_ext_from_multiplier(float(m_series[g_slot % len(m_series)]))
            else:
                i_ext_dbm = PHY_INTERFERENCE_TIERS_DBM[tier_name]

            if is_oracle_phy:
                n_tx_est = max(int(np.sum(env.edge_ue_m)), 1)
                inst_rates = np.clip(channel.preview_instantaneous_rates(i_ext_dbm, n_tx_est=n_tx_est), 1.0, 28.0)
            else:
                inst_rates = None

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
                c_list = [float(inst_rates[int(u)]) if is_oracle_phy else est.get_capacity(int(u)) for u in active]
                ob = np.stack([build_stress_qeco_obs(env, int(u), c_u) for u, c_u in zip(active, c_list)])
                qb = mlp_model.q_values_batch(ob)
                for i, u in enumerate(active):
                    u_int = int(u)
                    q_vecs[u_int] = qb[i]
                    actions[u_int] = int(np.argmax(qb[i]))

            for u in active:
                u = int(u)
                c_in = float(inst_rates[u]) if is_oracle_phy else est.get_capacity(u)
                inn_u = 0.0 if is_oracle_phy else est.get_innovation(u)

                if policy_name == "Greedy_Rule_EWMA":
                    actions[u] = _greedy_select(qs_zero, env, u, cap_override=c_in)
                elif policy_name == "Lyapunov_DPP_EWMA":
                    actions[u] = lyap_ctrl.select(env, u, capacity_override_per_sec=c_in)
                elif policy_name == "Binary_SafeRL_EWMA":
                    actions[u] = bin_shield.select(env, u, q_vecs[u], capacity_override_per_sec=c_in)
                elif policy_name == "Q_Shield_ZeroRetrain_EWMA":
                    actions[u], _ = qs_zero.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=c_in, capacity_innovation=inn_u,
                    )
                elif policy_name in ("Q_Shield_CoTrained_EWMA", "Q_Shield_CoTrained_OraclePHY"):
                    actions[u], _ = qs_co.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=c_in, capacity_innovation=inn_u,
                    )

            obs, lstm, done, _ = step_mec_phy_mac(env, actions, channel, i_ext_dbm)
            if policy_name == "Lyapunov_DPP_EWMA":
                lyap_ctrl.update_virtual_queues(env)
            est.update_from_accounting(env, t)
            if frozen_policies is not None:
                for u, p in enumerate(frozen_policies):
                    p.update_lstm(lstm[u])
            g_slot += 1

        rows.append(env.accounting.summarize(env, ep))
        total_arq_retx += channel.arq_retransmissions
        total_arq_drops += channel.arq_drops
        if channel.slot_sinr_samples:
            sinr_means.append(float(np.mean(channel.slot_sinr_samples)))
            cphy_means.append(float(np.mean(channel.slot_c_phy_samples)))
            per_means.append(float(np.mean(channel.slot_per_samples)))

    agg = aggregate(rows)
    return {
        "seed": seed,
        "tier": tier_name,
        "policy": policy_name,
        "beacon_drop_prob": beacon_drop_prob,
        "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "offloaded_fraction": agg["pooled_offloaded_fraction"],
        "mean_sinr_db": float(np.mean(sinr_means)) if sinr_means else 0.0,
        "mean_c_phy_mbps": float(np.mean(cphy_means)) if cphy_means else 0.0,
        "mean_per": float(np.mean(per_means)) if per_means else 0.0,
        "arq_retransmissions_per_ep": float(total_arq_retx / n_episodes),
        "arq_drops_per_ep": float(total_arq_drops / n_episodes),
    }


def run_branch_a2_phy_mac(cache_path: Path, n_episodes: int = 20, workers: int = 10) -> dict:
    m_series = _build_phy_dynamic_m_series()
    tiers = ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]
    policies = [
        "Original_QECO",
        "Greedy_Rule_EWMA",
        "Stress_QECO_Aligned_EWMA",
        "CMDP_DRL_EWMA",
        "Lyapunov_DPP_EWMA",
        "Binary_SafeRL_EWMA",
        "Q_Shield_ZeroRetrain_EWMA",
        "Q_Shield_CoTrained_EWMA",
        "Q_Shield_CoTrained_OraclePHY",
    ]
    tasks = []
    for tr in tiers:
        for pol in policies:
            for si, seed in enumerate(WORKLOAD_SEEDS):
                tasks.append((si, seed, tr, m_series, pol, 0.0, n_episodes, str(cache_path)))

    print(f"[Branch A2 PHY/MAC] Running {len(tasks)} tasks...", flush=True)
    t0 = time.perf_counter()
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_phy_mac_seed, tasks):
            recs.append(r)

    metrics = [
        "ue_energy_j", "ue_energy_per_completed_task_j",
        "wasted_ue_energy_fraction", "deadline_violation_fraction", "offloaded_fraction",
        "mean_sinr_db", "mean_c_phy_mbps", "mean_per", "arq_retransmissions_per_ep", "arq_drops_per_ep",
    ]
    stat_metrics = ("ue_energy_j", "ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction")
    f5_pairs = [
        ("Q_Shield_CoTrained_EWMA", "Original_QECO"),
        ("Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Stress_QECO_Aligned_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "CMDP_DRL_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Lyapunov_DPP_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Binary_SafeRL_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA"),
        ("Q_Shield_CoTrained_OraclePHY", "Q_Shield_CoTrained_EWMA"),
        ("Q_Shield_ZeroRetrain_EWMA", "Original_QECO"),
        ("Q_Shield_ZeroRetrain_EWMA", "Greedy_Rule_EWMA"),
    ]

    summary, paired, f5_families = {}, {}, {}
    for tr in tiers:
        summary[tr] = {}
        for pol in policies:
            sub = sorted([r for r in recs if r["tier"] == tr and r["policy"] == pol], key=lambda r: WORKLOAD_SEEDS.index(r["seed"]))
            summary[tr][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}
        paired[tr] = {}
        for pa, pb in f5_pairs:
            paired[tr][f"{pa}_vs_{pb}"] = {
                m: paired_seed_stats_v3(summary[tr][pa][m]["seed_means"], summary[tr][pb][m]["seed_means"])
                for m in stat_metrics
            }
        for m in stat_metrics:
            blocks = [paired[tr][f"{pa}_vs_{pb}"][m] for pa, pb in f5_pairs]
            fam_id = f"F5_Branch_A2_PHY_MAC:{tr}:{m}"
            f5_families[fam_id] = adjust_family_blocks(blocks, fam_id)

    # Stochastic 100 ms Beacon-Drop Sweep
    drop_probs = [0.0, 0.10, 0.30, 0.50, 1.00]
    drop_pols = ["Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "Greedy_Rule_EWMA", "Stress_QECO_Aligned_EWMA"]
    drop_tasks = []
    for tr in ("PHY_Medium", "PHY_Dynamic_Burst"):
        for dp in drop_probs:
            for pol in drop_pols:
                for si, seed in enumerate(WORKLOAD_SEEDS):
                    drop_tasks.append((si, seed, tr, m_series, pol, dp, n_episodes, str(cache_path)))

    print(f"[Branch A2 Beacon-Drop] Running {len(drop_tasks)} tasks...", flush=True)
    drop_recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_phy_mac_seed, drop_tasks):
            drop_recs.append(r)

    beacon_sweep = {}
    for tr in ("PHY_Medium", "PHY_Dynamic_Burst"):
        beacon_sweep[tr] = {}
        for pol in drop_pols:
            beacon_sweep[tr][pol] = []
            for dp in drop_probs:
                sub = sorted(
                    [r for r in drop_recs if r["tier"] == tr and r["policy"] == pol and abs(r["beacon_drop_prob"] - dp) < 1e-9],
                    key=lambda r: WORKLOAD_SEEDS.index(r["seed"]),
                )
                beacon_sweep[tr][pol].append({
                    "beacon_drop_prob": dp,
                    **{m: seed_stats_v3([r[m] for r in sub]) for m in stat_metrics},
                })

    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "tiers": tiers,
        "policies": policies,
        "multiplicity_families": f5_families,
        "summary": summary,
        "paired_comparisons": paired,
        "beacon_drop_sweep": beacon_sweep,
    }
    (OUT_DIR / "phy_mac_validation_10seed_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Branch B2: Non-Ideal Equivalent-Circuit Battery + Synthetic Indoor EH
# ---------------------------------------------------------------------------

@dataclass
class NonIdealBatteryConfig:
    capacity_mah: float = 2000.0
    initial_soc: float = 0.50
    r_int_ohm: float = 0.15
    v_cutoff_v: float = 3.0
    eta_mppt: float = 0.85
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    slot_duration_s: float = 0.1


class NonIdealBatteryV3:
    """Equivalent-circuit battery with nonlinear V_OC(SOC), R_int voltage sag, V_cut, and MPPT."""

    def __init__(self, config: NonIdealBatteryConfig) -> None:
        self.config = config
        self.stored_mah = float(config.capacity_mah * config.initial_soc)
        self.min_soc_seen = self.soc
        self.energy_induced_failures = 0
        self.voltage_sag_brownouts = 0
        self.cumulative_harvested_raw_mah = 0.0
        self.cumulative_discharged_draw_mah = 0.0

    @property
    def soc(self) -> float:
        return float(self.stored_mah / self.config.capacity_mah)

    @staticmethod
    def open_circuit_voltage(soc: float) -> float:
        s = float(np.clip(soc, 0.0, 1.0))
        return float(3.20 + 0.80 * s + 0.20 * s * s - 0.15 * math.exp(-15.0 * s))

    def solve_load(self, power_w: float) -> tuple[bool, float, float, float]:
        """Solve V_term * I_dis = P_tot -> (ok, i_dis_a, v_term_v, v_oc_v)."""
        v_oc = self.open_circuit_voltage(self.soc)
        p = max(float(power_w), 0.0)
        if p <= 0.0:
            return True, 0.0, v_oc, v_oc
        r = self.config.r_int_ohm
        disc = v_oc * v_oc - 4.0 * r * p
        if disc < 0.0:
            return False, float("inf"), 0.0, v_oc
        i_dis_a = (v_oc - math.sqrt(disc)) / (2.0 * r)
        v_term = v_oc - i_dis_a * r
        ok = (v_term >= self.config.v_cutoff_v)
        return ok, i_dis_a, v_term, v_oc

    def can_execute_action(self, power_w: float, duration_s: float | None = None) -> bool:
        dt = self.config.slot_duration_s if duration_s is None else float(duration_s)
        ok, i_dis_a, _, _ = self.solve_load(power_w)
        if not ok:
            return False
        q_internal_mah = (1000.0 * i_dis_a * dt / 3600.0) / self.config.eta_dis
        return self.stored_mah >= q_internal_mah

    def record_energy_failure(self, sag_induced: bool = False) -> None:
        self.energy_induced_failures += 1
        if sag_induced:
            self.voltage_sag_brownouts += 1

    def step(self, *, harvest_current_ma: float, action_power_w: float, duration_s: float | None = None) -> dict:
        dt = self.config.slot_duration_s if duration_s is None else float(duration_s)
        raw_h = max(float(harvest_current_ma), 0.0) * (dt / 3600.0)
        eff_h = raw_h * self.config.eta_mppt * self.config.eta_ch
        after_ch = min(self.config.capacity_mah, self.stored_mah + eff_h)

        ok, i_dis_a, v_term, v_oc = self.solve_load(action_power_w)
        if not ok:
            # Brownout under sag: cannot deliver P_tot at >= V_cut; clamp current at V_cut collapse
            self.voltage_sag_brownouts += 1
            dis_draw_mah = (1000.0 * (v_oc / (2.0 * max(self.config.r_int_ohm, 1e-6))) * dt / 3600.0)
            dis_int_mah = dis_draw_mah / self.config.eta_dis
            after_dis = max(0.0, after_ch - dis_int_mah)
            unmet = dis_int_mah - (after_ch - after_dis) + 1e-6
        else:
            dis_draw_mah = 1000.0 * i_dis_a * (dt / 3600.0)
            dis_int_mah = dis_draw_mah / self.config.eta_dis
            after_dis = max(0.0, after_ch - dis_int_mah)
            unmet = dis_int_mah - (after_ch - after_dis)

        self.stored_mah = after_dis
        self.min_soc_seen = min(self.min_soc_seen, self.soc)
        self.cumulative_harvested_raw_mah += raw_h
        self.cumulative_discharged_draw_mah += dis_draw_mah
        return {"unmet_mah": unmet, "v_term": v_term, "sag_ok": ok}


def _eval_branch_b2_seed(args) -> dict:
    seed_idx, seed, windows, trace_path_str, ckpt_root_str, profile_name, stress_name, cap = args
    trace = load_uclm_trace_v2(trace_path_str, split="test")
    zoh = ZeroOrderHoldMapping(trace.source_current_ma, trace.battery_voltage_v)
    ckpt_root = Path(ckpt_root_str)

    eh_model = FastDuelingMLP.load_npz(ckpt_root / "eh_aware_v3" / f"seed_{seed}" / "model.npz")
    noneh_model = FastDuelingMLP.load_npz(ckpt_root / "non_eh_retrained" / f"seed_{seed}" / "model.npz")
    cotrained_model = _load_cotrained_qshield_models()[seed_idx % 10]

    rng = np.random.default_rng(7000 + seed)
    ep_per_win = 5
    win_workloads = [[generate_workload(rng) for _ in range(ep_per_win)] for _ in windows]

    modes = [
        ("NonEH_Enabled", noneh_model, False, False, False),
        ("EH_v3_Enabled", eh_model, True, False, False),
        ("EH_v3_QShield", eh_model, True, True, False),
        ("EH_v3_CoTrained_QShield", eh_model, True, True, True),
    ]

    def scale_irrad(h_raw: float) -> float:
        if profile_name == "Outdoor_100pct":
            return h_raw
        if profile_name == "Synthetic_Indoor_10pct":
            return 0.10 * h_raw + 0.5
        if profile_name == "Synthetic_Indoor_2pct":
            return 0.02 * h_raw + 0.5
        raise ValueError(profile_name)

    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.accounting = EpisodeAccounting("power_time_v1")
    env.tran_cap_ue[:] = cap * env.duration
    qs_eh = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)
    qs_co = make_cotrained_shield(gamma_in=DEFAULT_GAMMA_IN)

    out_records = []
    for mode_name, model, eh_aware, use_qshield, fuse_cotrained in modes:
        mode_rows = []
        for w_idx, win in enumerate(windows):
            b_cfg = NonIdealBatteryConfig(
                capacity_mah=500.0, initial_soc=0.15, r_int_ohm=0.30,
                v_cutoff_v=3.0, eta_mppt=0.85, eta_ch=0.95, eta_dis=0.95, slot_duration_s=0.1,
            )
            batteries = [NonIdealBatteryV3(b_cfg) for _ in range(env.n_ue)]
            g_slot = int(win["start_slot_offset"])
            win_ep_rows = []

            for ep_idx, (sz, dn) in enumerate(win_workloads[w_idx]):
                env.reset(sz.copy(), dn.copy())
                qs_eh.reset_episode()
                qs_co.reset_episode()
                done = False
                while not done:
                    t = env.time_count
                    h_ma = scale_irrad(zoh.get_current_ma(g_slot))
                    actions = np.zeros(env.n_ue, dtype=int)
                    active = np.flatnonzero(sz[t] > 0)
                    if len(active) > 0:
                        ob = np.stack([
                            build_eh_obs(env, int(u), cap, batteries[int(u)].soc, h_ma, eh_aware)
                            for u in active
                        ])
                        qb = model.q_values_batch(ob)
                        qb_co = cotrained_model.q_values_batch(ob[:, :STRESS_QECO_FEATURES]) if fuse_cotrained else None
                        for i, u in enumerate(active):
                            u = int(u)
                            if fuse_cotrained and qb_co is not None:
                                w_eh = min(max(float(0.35 + 0.50 * ((1.0 - batteries[u].soc) ** 2)), 0.35), 0.85)
                                q_fused = (1.0 - w_eh) * (qb_co[i] - np.mean(qb_co[i])) + w_eh * (qb[i] - np.mean(qb[i]))
                                act, _ = qs_co.select(env, u, int(np.argmax(q_fused)), q_values=q_fused)
                            elif use_qshield:
                                act, _ = qs_eh.select(env, u, int(np.argmax(qb[i])), q_values=qb[i])
                            else:
                                act = int(np.argmax(qb[i]))
                            p_req = env.ue_p_comp if act == 0 else env.ue_p_tran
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
                        bat.step(harvest_current_ma=h_ma, action_power_w=float(watts[u]), duration_s=0.1)
                    g_slot += 1

                win_ep_rows.append(env.accounting.summarize(env, ep_idx))

            agg_w = aggregate(win_ep_rows)
            mode_rows.append({
                "ue_energy_j": agg_w["ue_only_total_energy"]["mean_per_episode"],
                "ue_energy_per_completed_task_j": agg_w["pooled_ue_energy_per_completed_task_j"],
                "deadline_violation_fraction": agg_w["pooled_deadline_violation_fraction"],
                "terminal_mean_soc": float(np.mean([b.soc for b in batteries])),
                "energy_failures": float(sum(b.energy_induced_failures for b in batteries)),
                "voltage_sag_brownouts": float(sum(b.voltage_sag_brownouts for b in batteries)),
            })

        keys = list(mode_rows[0].keys())
        out_records.append({
            "seed": seed,
            "profile": profile_name,
            "stress": stress_name,
            "mode": mode_name,
            **{k: float(np.mean([r[k] for r in mode_rows])) for k in keys},
        })
    return {"records": out_records}


def run_branch_b2_nonideal_eh(workers: int = 10) -> dict:
    t0 = time.perf_counter()
    trace_path = ROOT / ".datasets" / "uclm" / "dataset.csv"
    ckpt_root = ROOT / "eh_extension_v3" / "checkpoints"
    trace = load_uclm_trace_v2(trace_path, split="test")
    windows = select_stratified_test_windows(trace)

    # 1. 72-hour ENO sweep across 3 irradiance profiles: Ideal vs Non-Ideal Battery
    src = trace.source_current_ma
    volts = trace.battery_voltage_v
    ts = trace.timestamp
    hours = ((ts.astype("datetime64[h]") - ts.astype("datetime64[D]")).astype(int))
    day_start = int(np.flatnonzero(hours == 8)[0])
    horizon_minutes = 72 * 60
    sleep_w = 0.005
    active_w = 2.318
    duty_cycles = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 1.00]

    def profile_stream(prof: str) -> np.ndarray:
        raw = np.array([float(src[(day_start + m) % len(src)]) for m in range(horizon_minutes)], dtype=float)
        if prof == "Outdoor_100pct":
            return raw
        if prof == "Synthetic_Indoor_10pct":
            return 0.10 * raw + 0.5
        if prof == "Synthetic_Indoor_2pct":
            return 0.02 * raw + 0.5
        raise ValueError(prof)

    eno_72h = {}
    for prof in ("Outdoor_100pct", "Synthetic_Indoor_10pct", "Synthetic_Indoor_2pct"):
        stream = profile_stream(prof)
        mean_h = float(np.mean(stream))
        delta_ideal = eno_duty_cycle_threshold(mean_h, active_w, sleep_w, v_nom=3.7, eta_ch=0.95, eta_dis=0.95)
        delta_nonideal = eno_duty_cycle_threshold(mean_h * 0.85, active_w, sleep_w, v_nom=3.65, eta_ch=0.95, eta_dis=0.95)
        ideal_rows, nonideal_rows = [], []
        for dc in duty_cycles:
            eff_w = dc * active_w + (1.0 - dc) * sleep_w
            # Ideal
            bat_i = BatteryAccountV2(BatteryConfigV2(capacity_mah=2000.0, initial_soc=0.50))
            depl_i, brown_i = None, 0
            for m in range(horizon_minutes):
                v = float(volts[(day_start + m) % len(volts)])
                v = v if v > 2.5 else 3.7
                sr = bat_i.step(slot_idx=m, harvest_current_ma=float(stream[m]), action_power_w=eff_w, duration_s=60.0, voltage_v=v)
                if sr.unmet_discharge_mah > 1e-9 or bat_i.soc <= 1e-6:
                    brown_i += 1
                    if depl_i is None:
                        depl_i = (m + 1) / 60.0
            ideal_rows.append({
                "duty_cycle": dc,
                "survived_72h_zero_brownout": brown_i == 0,
                "first_depletion_hour": round(depl_i, 3) if depl_i is not None else None,
                "final_soc_pct": round(100.0 * bat_i.soc, 2),
            })

            # Non-Ideal
            bat_n = NonIdealBatteryV3(NonIdealBatteryConfig(capacity_mah=2000.0, initial_soc=0.50, r_int_ohm=0.15))
            depl_n, brown_n = None, 0
            for m in range(horizon_minutes):
                sr = bat_n.step(harvest_current_ma=float(stream[m]), action_power_w=eff_w, duration_s=60.0)
                if sr["unmet_mah"] > 1e-9 or not sr["sag_ok"] or bat_n.soc <= 1e-6:
                    brown_n += 1
                    if depl_n is None:
                        depl_n = (m + 1) / 60.0
            nonideal_rows.append({
                "duty_cycle": dc,
                "survived_72h_zero_brownout": brown_n == 0,
                "first_depletion_hour": round(depl_n, 3) if depl_n is not None else None,
                "final_soc_pct": round(100.0 * bat_n.soc, 2),
                "voltage_sag_brownouts": bat_n.voltage_sag_brownouts,
            })

        eno_72h[prof] = {
            "mean_harvest_ma": round(mean_h, 4),
            "analytic_delta_star_ideal": round(delta_ideal, 6),
            "analytic_delta_star_nonideal": round(delta_nonideal, 6),
            "ideal_battery": ideal_rows,
            "nonideal_battery": nonideal_rows,
        }

    # 2. 10-seed 16-window Tight-Reserve NonIdeal evaluation
    tasks = []
    for prof in ("Outdoor_100pct", "Synthetic_Indoor_10pct", "Synthetic_Indoor_2pct"):
        for st_name in ("Medium", "High"):
            cap = STRESS_CAPS[st_name]
            for si, seed in enumerate(EH_SEEDS):
                tasks.append((si, seed, windows, str(trace_path), str(ckpt_root), prof, st_name, cap))

    print(f"[Branch B2 NonIdeal EH] Running {len(tasks)} seed-profile-stress tasks...", flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_eval_branch_b2_seed, tasks):
            recs.extend(res["records"])

    metrics = ["ue_energy_j", "ue_energy_per_completed_task_j", "deadline_violation_fraction", "terminal_mean_soc", "energy_failures", "voltage_sag_brownouts"]
    stat_metrics = ("ue_energy_j", "ue_energy_per_completed_task_j", "deadline_violation_fraction", "terminal_mean_soc")
    modes = ["NonEH_Enabled", "EH_v3_Enabled", "EH_v3_QShield", "EH_v3_CoTrained_QShield"]
    b2_pairs = [
        ("EH_v3_CoTrained_QShield", "EH_v3_Enabled"),
        ("EH_v3_CoTrained_QShield", "NonEH_Enabled"),
        ("EH_v3_CoTrained_QShield", "EH_v3_QShield"),
        ("EH_v3_QShield", "EH_v3_Enabled"),
        ("EH_v3_Enabled", "NonEH_Enabled"),
    ]
    stratified_summary, paired, f6_families = {}, {}, {}
    for prof in ("Outdoor_100pct", "Synthetic_Indoor_10pct", "Synthetic_Indoor_2pct"):
        stratified_summary[prof] = {}
        paired[prof] = {}
        for st_name in ("Medium", "High"):
            stratified_summary[prof][st_name] = {}
            for m_mode in modes:
                sub = sorted(
                    [r for r in recs if r["profile"] == prof and r["stress"] == st_name and r["mode"] == m_mode],
                    key=lambda r: EH_SEEDS.index(r["seed"]),
                )
                stratified_summary[prof][st_name][m_mode] = {k: seed_stats_v3([r[k] for r in sub]) for k in metrics}
            paired[prof][st_name] = {}
            for pa, pb in b2_pairs:
                paired[prof][st_name][f"{pa}_vs_{pb}"] = {
                    k: paired_seed_stats_v3(
                        stratified_summary[prof][st_name][pa][k]["seed_means"],
                        stratified_summary[prof][st_name][pb][k]["seed_means"],
                    )
                    for k in stat_metrics
                }
            for k in stat_metrics:
                blocks = [paired[prof][st_name][f"{pa}_vs_{pb}"][k] for pa, pb in b2_pairs]
                fam_id = f"F6_Branch_B2_NonIdeal_EH:{prof}:{st_name}:{k}"
                f6_families[fam_id] = adjust_family_blocks(blocks, fam_id)

    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "note": "Synthetic_Indoor_10pct and Synthetic_Indoor_2pct are synthetic attenuations of outdoor UCLM data, not real indoor factory measurements.",
        "eno_72h_ideal_vs_nonideal": eno_72h,
        "multiplicity_families": f6_families,
        "tight_reserve_summary": stratified_summary,
        "paired_comparisons": paired,
    }
    (OUT_DIR / "nonideal_eh_sensitivity_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Scalability & Workload Heterogeneity Sweeps
# ---------------------------------------------------------------------------

def _eval_scale_seed(args) -> dict:
    sweep_group, config_label, n_ue, n_edge, arr_prob, d_max, stress_name, cap, pol_name, seed_idx, seed, n_ep = args
    n_time = 100 + d_max
    fixed_state = _load_fixed_ue_energy_state(n_ue)
    rng = np.random.default_rng(seed)
    workloads = [
        generate_workload(rng, n_time=n_time, n_ue=n_ue, max_delay=d_max, arrive_prob=arr_prob)
        for _ in range(n_ep)
    ]

    mlp_model = None
    if pol_name in ("Stress_QECO_Aligned", "Binary_SafeRL"):
        mlp_model = _load_models_by_dir("stress_qeco_aligned_checkpoints", "stress_qeco_aligned.npz")[seed_idx % 10]
    elif pol_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
        mlp_model = _load_cotrained_qshield_models()[seed_idx % 10]

    env = MEC(n_ue, n_edge, n_time, Config.N_COMPONENT, d_max)
    env.ue_energy_state = fixed_state.copy()
    env.tran_cap_ue[:] = cap * env.duration
    env.accounting = EpisodeAccounting("power_time_v1")

    qs_noq = QShieldSelector(
        lambda_slack=0.0, lambda_edge_balance=0.06, gamma_q=0.0,
        use_q_guidance=False, use_waste_fallback=True, use_edge_tiebreak=True,
    )
    qs_co = make_cotrained_shield()
    lyap_ctrl = LyapunovDPPController(n_ue=n_ue, v_lyap=10.0, beta_z=4.0, eps_dpp=0.05)
    bin_shield = BinarySafeRLShield()
    est = OnlineCapacityEstimator(n_ue=n_ue, initial_capacity=Config.UE_TRAN_CAP)
    use_ewma = (pol_name == "Q_Shield_CoTrained_EWMA")

    rows, lats_ms = [], []
    for ep, (sz, dn) in enumerate(workloads):
        env.reset(sz.copy(), dn.copy())
        qs_noq.reset_episode()
        qs_co.reset_episode()
        lyap_ctrl.reset_episode(n_ue)
        bin_shield.reset_episode()
        done = False
        while not done:
            t = env.time_count
            actions = np.zeros(n_ue, dtype=int)
            q_vecs = {}
            active = np.flatnonzero(sz[t] > 0)
            if mlp_model is not None and len(active) > 0:
                for u in active:
                    u_int = int(u)
                    c_in = est.get_capacity(u_int) if use_ewma else cap
                    qv = project_q_values_multi_edge(mlp_model, env, u_int, c_in)
                    q_vecs[u_int] = qv
                    actions[u_int] = int(np.argmax(qv))

            for u in active:
                u = int(u)
                c_ov = est.get_capacity(u) if use_ewma else None
                inn_u = est.get_innovation(u) if use_ewma else 0.0
                if pol_name == "Greedy_Rule":
                    actions[u] = _greedy_select(qs_co, env, u, cap_override=None)
                elif pol_name == "Lyapunov_DPP":
                    actions[u] = lyap_ctrl.select(env, u, capacity_override_per_sec=None)
                elif pol_name == "Binary_SafeRL":
                    actions[u] = bin_shield.select(env, u, q_vecs[u], capacity_override_per_sec=None)
                elif pol_name == "Q_Shield_NoQ":
                    actions[u], _ = qs_noq.select(env, u, 0, q_values=None)
                elif pol_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
                    actions[u], _ = qs_co.select(
                        env, u, actions[u], q_values=q_vecs.get(u),
                        capacity_override_per_sec=c_ov, capacity_innovation=inn_u,
                    )

            _, _, done = env.step(actions)
            if pol_name == "Lyapunov_DPP":
                lyap_ctrl.update_virtual_queues(env)
            if use_ewma:
                est.update_from_accounting(env, t)
        if pol_name in ("Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
            lats_ms.extend(x * 1000.0 for x in qs_co.decision_times_s)
        elif pol_name == "Q_Shield_NoQ":
            lats_ms.extend(x * 1000.0 for x in qs_noq.decision_times_s)
        rows.append(env.accounting.summarize(env, ep))

    agg = aggregate(rows)
    return {
        "group": sweep_group,
        "config": config_label,
        "stress": stress_name,
        "policy": pol_name,
        "seed": seed,
        "ue_energy_j": agg["ue_only_total_energy"]["mean_per_episode"],
        "ue_energy_per_completed_task_j": agg["pooled_ue_energy_per_completed_task_j"],
        "deadline_violation_fraction": agg["pooled_deadline_violation_fraction"],
        "wasted_ue_energy_fraction": agg["pooled_wasted_ue_energy_fraction"],
        "decision_latency_ms": float(np.mean(lats_ms)) if lats_ms else 0.0,
    }


def run_scalability_and_workload_sweeps(n_episodes: int = 20, workers: int = 10) -> dict:
    configs = [
        ("scale", "UE20_E2", 20, 2, 0.30, 10),
        ("scale", "UE40_E4", 40, 4, 0.30, 10),
        ("scale", "UE60_E6", 60, 6, 0.30, 10),
        ("scale", "UE40_E2", 40, 2, 0.30, 10),
        ("arrival", "p_0.20", 20, 2, 0.20, 10),
        ("arrival", "p_0.30", 20, 2, 0.30, 10),
        ("arrival", "p_0.45", 20, 2, 0.45, 10),
        ("deadline", "Dmax_8", 20, 2, 0.30, 8),
        ("deadline", "Dmax_10", 20, 2, 0.30, 10),
        ("deadline", "Dmax_14", 20, 2, 0.30, 14),
    ]
    policies = [
        "Greedy_Rule", "Lyapunov_DPP", "Stress_QECO_Aligned",
        "Binary_SafeRL", "Q_Shield_NoQ", "Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA",
    ]
    tasks = []
    for grp, lbl, nu, ne, pr, dm in configs:
        for st_name in ("Medium", "High"):
            cap = STRESS_CAPS[st_name]
            for pol in policies:
                for si, seed in enumerate(WORKLOAD_SEEDS):
                    tasks.append((grp, lbl, nu, ne, pr, dm, st_name, cap, pol, si, seed, n_episodes))

    print(f"[Scalability & Workload] Running {len(tasks)} tasks...", flush=True)
    t0 = time.perf_counter()
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(_eval_scale_seed, tasks):
            recs.append(r)

    metrics = ["ue_energy_j", "ue_energy_per_completed_task_j", "deadline_violation_fraction", "wasted_ue_energy_fraction", "decision_latency_ms"]
    summary = {}
    for grp, lbl, nu, ne, pr, dm in configs:
        summary.setdefault(grp, {})[lbl] = {"n_ue": nu, "n_edge": ne, "arrive_prob": pr, "d_max": dm}
        for st_name in ("Medium", "High"):
            summary[grp][lbl][st_name] = {}
            for pol in policies:
                sub = sorted(
                    [r for r in recs if r["group"] == grp and r["config"] == lbl and r["stress"] == st_name and r["policy"] == pol],
                    key=lambda r: WORKLOAD_SEEDS.index(r["seed"]),
                )
                summary[grp][lbl][st_name][pol] = {m: seed_stats_v3([r[m] for r in sub]) for m in metrics}

    out = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "policies": policies,
        "summary": summary,
    }
    (OUT_DIR / "scalability_workload_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Compute Footprint & Single-Thread Host-CPU Latency Audit
# ---------------------------------------------------------------------------

def run_compute_footprint_audit(n_iters: int = 10000) -> dict:
    cache_path = _get_frozen_cache_v3()
    frozen_u0 = _load_frozen_from_cache(cache_path)[0]
    co_model = _load_cotrained_qshield_models()[0]
    eh_model = FastDuelingMLP.load_npz(ROOT / "eh_extension_v3" / "checkpoints" / "eh_aware_v3" / "seed_101" / "model.npz")

    def count_mlp(m: FastDuelingMLP) -> dict:
        arrs = [m.w1, m.b1, m.w2, m.b2, m.vw, m.vb, m.aw, m.ab]
        params = sum(int(a.size) for a in arrs)
        nbytes = sum(int(a.nbytes) for a in arrs)
        macs = int(m.w1.size + m.w2.size + m.vw.size + m.aw.size)
        return {"params": params, "macs": macs, "float32_bytes": nbytes, "float32_kib": round(nbytes / 1024.0, 2), "int8_projected_bytes": params}

    lstm_arrs = [
        frozen_u0.lstm_kernel, frozen_u0.lstm_bias,
        frozen_u0.w1, frozen_u0.b1, frozen_u0.w12, frozen_u0.b12,
        frozen_u0.v_w2, frozen_u0.v_b2, frozen_u0.a_w2, frozen_u0.a_b2,
    ]
    qeco_per_ue_params = sum(int(a.size) for a in lstm_arrs)
    qeco_per_ue_bytes = sum(int(a.nbytes) for a in lstm_arrs)

    # Setup realistic MEC state for N=10,000 single-thread latency benchmark
    env = MEC(Config.N_UE, Config.N_EDGE, Config.N_TIME, Config.N_COMPONENT, Config.MAX_DELAY)
    env.accounting = EpisodeAccounting("power_time_v1")
    rng = np.random.default_rng(1101)
    sz, dn = generate_workload(rng)
    obs, _ = env.reset(sz, dn)
    for _ in range(25):
        act = np.zeros(env.n_ue, dtype=int)
        for u in np.flatnonzero(sz[env.time_count] > 0):
            act[int(u)] = int(rng.integers(0, 3))
        obs, _, _ = env.step(act)
    # Ensure slot has an arriving task on UE 0
    t_now = env.time_count
    env.arrive_task_size[t_now, 0] = 4.2
    env.arrive_task_dens[t_now, 0] = 0.297
    obs[0, 0] = 4.2

    qs_co = make_cotrained_shield()
    qs_zero = make_zeroretrain_shield()
    est = OnlineCapacityEstimator(n_ue=Config.N_UE, initial_capacity=8.49)
    ob9 = build_stress_qeco_obs(env, 0, 8.49)

    # Warmup
    for _ in range(500):
        qv = co_model.q_values(ob9)
        qs_co.select(env, 0, int(np.argmax(qv)), q_values=qv, capacity_override_per_sec=8.49, capacity_innovation=0.05)
        qs_zero.select(env, 0, 1, q_values=qv, capacity_override_per_sec=8.49, capacity_innovation=0.05)
        frozen_u0.q_values(obs[0])

    def bench(fn) -> dict:
        times_ms = np.empty(n_iters, dtype=float)
        for i in range(n_iters):
            t0 = time.perf_counter_ns()
            fn()
            t1 = time.perf_counter_ns()
            times_ms[i] = (t1 - t0) / 1e6
        return {
            "n_iters": n_iters,
            "mean_ms": round(float(np.mean(times_ms)), 5),
            "median_ms": round(float(np.median(times_ms)), 5),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 5),
            "p99_ms": round(float(np.percentile(times_ms, 99)), 5),
        }

    qs_co.reset_episode()
    qs_zero.reset_episode()
    lat_mlp = bench(lambda: co_model.q_values(ob9))
    qv_fixed = co_model.q_values(ob9)
    lat_shield = bench(lambda: qs_co.select(env, 0, 1, q_values=qv_fixed, capacity_override_per_sec=8.49, capacity_innovation=0.05))
    qs_co.reset_episode()

    def e2e_cotrained():
        o = build_stress_qeco_obs(env, 0, est.get_capacity(0))
        q = co_model.q_values(o)
        qs_co.select(env, 0, int(np.argmax(q)), q_values=q, capacity_override_per_sec=est.get_capacity(0), capacity_innovation=est.get_innovation(0))

    def e2e_zeroretrain():
        q = frozen_u0.q_values(obs[0])
        qs_zero.select(env, 0, int(np.argmax(q)), q_values=q, capacity_override_per_sec=est.get_capacity(0), capacity_innovation=est.get_innovation(0))

    lat_e2e_co = bench(e2e_cotrained)
    lat_e2e_zero = bench(e2e_zeroretrain)

    audit = {
        "host_info": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "machine": platform.machine(),
            "processor": platform.processor(),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "model_footprints": {
            "CoTrained_QShield_and_StressQECO": count_mlp(co_model),
            "EH_QECO_v3": count_mlp(eh_model),
            "Original_QECO_per_UE": {
                "params": qeco_per_ue_params,
                "float32_bytes": qeco_per_ue_bytes,
                "float32_kib": round(qeco_per_ue_bytes / 1024.0, 2),
            },
            "Original_QECO_20UE_total": {
                "params": qeco_per_ue_params * 20,
                "float32_bytes": qeco_per_ue_bytes * 20,
                "float32_kib": round((qeco_per_ue_bytes * 20) / 1024.0, 2),
            },
            "Stage2_FIFO_plus_EWMA_scratch_bytes_est": 512,
        },
        "single_thread_cpu_latency_ms": {
            "FastDuelingMLP_q_values": lat_mlp,
            "QShieldSelector_select": lat_shield,
            "CoTrained_end_to_end": lat_e2e_co,
            "ZeroRetrain_end_to_end": lat_e2e_zero,
        },
    }
    (OUT_DIR / "compute_footprint_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Run physical-fidelity (A2, B2), scalability, and compute audit.")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _get_frozen_cache_v3()

    run_branch_a2_phy_mac(cache_path, n_episodes=args.episodes, workers=args.workers)
    run_branch_b2_nonideal_eh(workers=args.workers)
    run_scalability_and_workload_sweeps(n_episodes=args.episodes, workers=args.workers)
    run_compute_footprint_audit(n_iters=10000)
    fdr_summary = finalize_global_fdr_v3(OUT_DIR)
    print(f"=== PHYSICAL, SCALABILITY & GLOBAL FDR COMPLETE ({fdr_summary['m']} total paired blocks) ===", flush=True)


if __name__ == "__main__":
    main()
