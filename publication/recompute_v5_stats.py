"""Recompute v5 confirmatory (n=25) and exploratory (n=25 & n=10) statistics
and deterministically generate Tables III--X LaTeX files from archived JSONs.

Sources:
- publication/evidence_v5/static_fresh25_confirmatory_v5.json (n=25 disjoint seeds + val10)
- publication/evidence_v5/rebuilt_ablation_and_pareto_v5.json
- publication/evidence_v5/dynamic_phy_and_lowtx_additions_v5.json (n=10 additions)
- publication/evidence_v5/structural_mismatch_and_stale_audit_v5.json (n=10)
- publication/evidence_v3/{dynamic_traffic_trace_10seed_v3,phy_mac_validation_10seed_v3,scalability_workload_v3}.json
- publication/evidence_v4/{model_mismatch_robustness_v4,external_edf_baseline_v4,proxy_and_power_sensitivity_v4,wireless_scalability_and_cpu_audit_v4}.json
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
EV3 = ROOT / "evidence_v3"
EV4 = ROOT / "evidence_v4"
EV5 = ROOT / "evidence_v5"

_SIGNS_10 = np.array(list(itertools.product([-1.0, 1.0], repeat=10)), dtype=np.float64)


def exact_signflip_p(diff: np.ndarray) -> float:
    n = len(diff)
    obs = abs(float(np.sum(diff)))
    if obs <= 1e-15 or float(np.max(np.abs(diff))) <= 1e-15:
        return 1.0
    tol = max(1e-12, 1e-12 * obs)
    if n <= 12:
        perms = np.abs(_SIGNS_10 @ diff)
        return float(np.mean(perms >= obs - tol))
    if n == 25:
        w0 = float(diff[0])
        s12 = (2 * ((np.arange(1 << 12)[:, None] >> np.arange(12)) & 1) - 1) @ diff[1:13]
        s12b = np.sort((2 * ((np.arange(1 << 12)[:, None] >> np.arange(12)) & 1) - 1) @ diff[13:25])
        hi = obs - tol - w0 - s12
        lo = -obs + tol - w0 - s12
        cnt = int(np.sum(4096 - np.searchsorted(s12b, hi, side="left") + np.searchsorted(s12b, lo, side="right")))
        return float(cnt / (1 << 24))
    raise ValueError(f"Unsupported sample size {n} for exact permutation")


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_stats_from_seeds(a: List[float], b: List[float], scale: float = 1.0) -> Dict:
    arr_a = np.asarray(a, dtype=np.float64) * scale
    arr_b = np.asarray(b, dtype=np.float64) * scale
    diff = arr_a - arr_b
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    dz = mean_d / sd_d if sd_d > 1e-15 else 0.0
    t_stat = mean_d / se_d if sd_d > 1e-15 else 0.0
    p_param = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if sd_d > 1e-15 else 1.0
    p_sf = exact_signflip_p(diff)
    return {
        "n": n,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95": [ci_lo, ci_hi],
        "cohens_dz": dz,
        "t_stat": t_stat,
        "parametric_p": p_param,
        "exact_signflip_p": p_sf,
    }


def _fmt_signed(val: float, dec: int = 4) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}{abs(val):.{dec}f}"


def _fmt_ci(ci: List[float], dec: int = 4) -> str:
    return f"$[{_fmt_signed(ci[0], dec)}, {_fmt_signed(ci[1], dec)}]$"


def _fmt_p_sci(p: float, threshold: float = 0.001) -> str:
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return rf"${mant:.1f}\!\times\!10^{{{exp}}}$"
    if p < threshold:
        return f"${p:.4f}$"
    return f"${p:.4f}$"


def _fmt_p_holm(p: float, bold_sig: bool = True) -> str:
    s = _fmt_p_sci(p).strip("$")
    if bold_sig and p <= 0.05 + 1e-12:
        return rf"$\mathbf{{{s}}}$"
    return f"${s}$"


def _fmt_msd(block: Dict, scale: float = 1.0, dec: int = 4) -> str:
    return f"${block['mean']*scale:.{dec}f}\\pm{block['sd']*scale:.{dec}f}$"


def _fmt_msd_b(block: Dict, scale: float = 1.0, dec: int = 4) -> str:
    return rf"$\mathbf{{{block['mean']*scale:.{dec}f}\pm{block['sd']*scale:.{dec}f}}}$"


def main() -> None:
    st25 = json.loads((EV5 / "static_fresh25_confirmatory_v5.json").read_text(encoding="utf-8"))
    par_p = EV5 / "rebuilt_ablation_and_pareto_v5.json"
    par_d = json.loads(par_p.read_text(encoding="utf-8"))
    dyn_phy5 = json.loads((EV5 / "dynamic_phy_and_lowtx_additions_v5.json").read_text(encoding="utf-8"))
    struct5 = json.loads((EV5 / "structural_mismatch_and_stale_audit_v5.json").read_text(encoding="utf-8"))

    dyn3 = json.loads((EV3 / "dynamic_traffic_trace_10seed_v3.json").read_text(encoding="utf-8"))
    phy3 = json.loads((EV3 / "phy_mac_validation_10seed_v3.json").read_text(encoding="utf-8"))
    sc3 = json.loads((EV3 / "scalability_workload_v3.json").read_text(encoding="utf-8"))
    mm4 = json.loads((EV4 / "model_mismatch_robustness_v4.json").read_text(encoding="utf-8"))
    edf4 = json.loads((EV4 / "external_edf_baseline_v4.json").read_text(encoding="utf-8"))
    pp4 = json.loads((EV4 / "proxy_and_power_sensitivity_v4.json").read_text(encoding="utf-8"))
    wsc4 = json.loads((EV4 / "wireless_scalability_and_cpu_audit_v4.json").read_text(encoding="utf-8"))

    # Populate clean_ablation_ladder inside rebuilt_ablation_and_pareto_v5.json
    ladder_specs = [
        ("S0_Stress_QECO_Aligned", "Stress_QECO_Aligned"),
        ("S1_Plus_Feas_Only", "Abl_Feas_Only"),
        ("S2_Plus_Waste_Fallback", "Abl_Waste_Fallback"),
        ("S3_Plus_Edge_Balance_NoQAl", "Q_Shield_NoQ_Aligned"),
        ("S4_Plus_CoTrained_Q_Oracle", "Q_Shield_CoTrained"),
        ("S5_Plus_Online_EWMA", "Q_Shield_CoTrained_EWMA"),
    ]
    par_d["clean_ablation_ladder"] = {
        st: {lbl: st25["summary"][st][pkey] for lbl, pkey in ladder_specs}
        for st in ("Medium", "High", "Extreme_OOD")
    }
    par_d["n_seeds_ladder"] = st25["n_seeds"]
    par_p.write_text(json.dumps(par_d, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 1. Pre-specified Primary Confirmatory Family (m=20) on n=25 Fresh Seeds
    # ------------------------------------------------------------------
    core_comparators = [
        ("Nominal_QECO_Fixed", "Nominal-QECO-Fixed"),
        ("Stress_QECO_Aligned", "Stress-QECO-Aligned"),
        ("Greedy_Rule", "Greedy-Rule (Oracle)"),
        ("Greedy_Rule_WasteMin", "Greedy-Rule + Waste-Min"),
        ("Binary_SafeRL", "Binary-SafeRL (Adapted)"),
        ("Q_Shield_NoQ_Aligned", "Q-Shield (No-Q Aligned)"),
    ]
    conf_rows = []
    for tier in ("Medium", "High"):
        for pk, pl in core_comparators:
            for met, sc, ml in (
                ("ue_energy_per_completed_task_j", 1.0, "E_comp"),
                ("deadline_violation_fraction", 100.0, "V_viol_pp"),
            ):
                res = paired_stats_from_seeds(
                    st25["summary"][tier]["Q_Shield_CoTrained"][met]["seed_means"],
                    st25["summary"][tier][pk][met]["seed_means"],
                    scale=sc,
                )
                res.update({
                    "tier": tier, "comparator": pk, "comparator_label": pl, "metric": ml,
                    "direction": "QShield_better" if res["mean_diff"] < 0 else "Comparator_better",
                })
                conf_rows.append(res)

    adj20_sf = holm_adjust([r["exact_signflip_p"] for r in conf_rows])
    adj20_t = holm_adjust([r["parametric_p"] for r in conf_rows])
    for r, psf, pt in zip(conf_rows, adj20_sf, adj20_t):
        r["holm_confirmatory_m20_sf_p"] = psf
        r["holm_confirmatory_m20_t_p"] = pt

    n_sig_20_sf = sum(1 for r in conf_rows if r["holm_confirmatory_m20_sf_p"] <= 0.05)
    n_qshield_fav = sum(1 for r in conf_rows if r["holm_confirmatory_m20_sf_p"] <= 0.05 and r["mean_diff"] < 0)
    n_comp_fav = sum(1 for r in conf_rows if r["holm_confirmatory_m20_sf_p"] <= 0.05 and r["mean_diff"] > 0)

    # ------------------------------------------------------------------
    # 2. Full 352-Contrast Static Family on Fresh n=25 Seeds (exact 2^25 Holm!)
    # 22 contrasts across all 16 full-tier policies x 4 tiers x 4 metrics = 352
    # ------------------------------------------------------------------
    f1_contrasts_22 = [
        ("Q_Shield_CoTrained", "Original_QECO"),
        ("Q_Shield_CoTrained", "Nominal_QECO_Fixed"),
        ("Q_Shield_CoTrained", "Always_Local"),
        ("Q_Shield_CoTrained", "EDF_Crossover"),
        ("Q_Shield_CoTrained", "Greedy_Rule"),
        ("Q_Shield_CoTrained", "Stress_QECO_Aligned"),
        ("Q_Shield_CoTrained", "CMDP_DRL"),
        ("Q_Shield_CoTrained", "Lyapunov_DPP"),
        ("Q_Shield_CoTrained", "Binary_SafeRL"),
        ("Q_Shield_CoTrained", "Q_Shield_NoQ_Aligned"),
        ("Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
        ("Q_Shield_CoTrained_EWMA", "Q_Shield_CoTrained"),
        ("Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Stress_QECO_Aligned_EWMA"),
        ("Q_Shield_ZeroRetrain", "Original_QECO"),
        ("Q_Shield_ZeroRetrain", "Nominal_QECO_Fixed"),
        ("Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Q_Shield_ZeroRetrain", "Q_Shield_NoQ_Aligned"),
        ("Q_Shield_ZeroRetrain_EWMA", "Q_Shield_ZeroRetrain"),
        ("Nominal_QECO_Fixed", "Original_QECO"),
        ("Stress_QECO_Aligned", "Nominal_QECO_Fixed"),
        ("Binary_SafeRL", "Stress_QECO_Aligned"),
    ]
    f1_metrics = [
        ("ue_energy_j", 1.0),
        ("ue_energy_per_completed_task_j", 1.0),
        ("wasted_ue_energy_fraction", 100.0),
        ("deadline_violation_fraction", 100.0),
    ]
    f1_rows_352 = []
    for tier in ("Normal", "Medium", "High", "Extreme_OOD"):
        for pa, pb in f1_contrasts_22:
            for met, sc in f1_metrics:
                st_r = paired_stats_from_seeds(
                    st25["summary"][tier][pa][met]["seed_means"],
                    st25["summary"][tier][pb][met]["seed_means"],
                    scale=sc,
                )
                st_r.update({"tier": tier, "pa": pa, "pb": pb, "metric": met})
                f1_rows_352.append(st_r)
    assert len(f1_rows_352) == 352
    h352_sf = holm_adjust([r["exact_signflip_p"] for r in f1_rows_352])
    h352_t = holm_adjust([r["parametric_p"] for r in f1_rows_352])
    for r, psf, pt in zip(f1_rows_352, h352_sf, h352_t):
        r["holm352_sf_p"] = psf
        r["holm352_t_p"] = pt

    f1_audit_352 = {
        "n_seeds": 25,
        "m_total": 352,
        "min_possible_signflip_p": 2.0 / (1 << 25),
        "min_possible_signflip_holm_352": 352 * (2.0 / (1 << 25)),
        "signflip_holm352_rejections_alpha05": int(sum(1 for p in h352_sf if p <= 0.05)),
        "parametric_t_holm352_rejections_alpha05": int(sum(1 for p in h352_t if p <= 0.05)),
        "confirmatory_m20_sig": n_sig_20_sf,
        "confirmatory_m20_qshield_favor": n_qshield_fav,
        "confirmatory_m20_comparator_favor": n_comp_fav,
    }
    f1_lookup = {(r["tier"], r["pa"], r["pb"], r["metric"]): r for r in f1_rows_352}

    # ------------------------------------------------------------------
    # 3. Exploratory n=25 Extras (Always_Local, Extreme_OOD, Mode, Backbone-Agnostic Fallback)
    # ------------------------------------------------------------------
    exp_static = []
    for tier, pa, pb in (
        ("Normal", "Q_Shield_CoTrained", "Nominal_QECO_Fixed"),
        ("Medium", "Q_Shield_CoTrained", "EDF_Crossover"),
        ("Medium", "Q_Shield_CoTrained", "CMDP_DRL"),
        ("Medium", "Q_Shield_CoTrained", "Lyapunov_DPP"),
        ("High", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Always_Local"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Stress_QECO_Aligned"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Binary_SafeRL"),
    ):
        row = {"tier": tier, "pa": pa, "pb": pb}
        for met, sc, key in (
            ("ue_energy_per_completed_task_j", 1.0, "E_comp"),
            ("ue_energy_per_arrived_task_j", 1.0, "E_arr"),
            ("deadline_violation_fraction", 100.0, "V_viol_pp"),
        ):
            r = paired_stats_from_seeds(st25["summary"][tier][pa][met]["seed_means"], st25["summary"][tier][pb][met]["seed_means"], scale=sc)
            if (tier, pa, pb, met) in f1_lookup:
                r["holm352_sf_p"] = f1_lookup[(tier, pa, pb, met)]["holm352_sf_p"]
            row[key] = r
        exp_static.append(row)

    # Clean Ablation & Backbone-Agnostic Fallback contrasts (n=25)
    abl_contrasts = []
    for tier in ("Medium", "High", "Extreme_OOD"):
        for lbl, pa, pb in (
            ("S1_Feas_vs_S0_StressAl", "Abl_Feas_Only", "Stress_QECO_Aligned"),
            ("S2_WasteMin_vs_S1_Feas", "Abl_Waste_Fallback", "Abl_Feas_Only"),
            ("S4_CoTr_vs_S3_NoQAl", "Q_Shield_CoTrained", "Q_Shield_NoQ_Aligned"),
            ("EDF_WasteMin_vs_EDF", "EDF_Crossover_WasteMin", "EDF_Crossover"),
            ("Greedy_WasteMin_vs_Greedy", "Greedy_Rule_WasteMin", "Greedy_Rule"),
            ("ZeroRetr_NomFix_vs_NomFix", "ZeroRetrain_On_NominalFixed", "Nominal_QECO_Fixed"),
            ("ZeroRetr_Orig_vs_ZeroRetr_NomFix", "Q_Shield_ZeroRetrain", "ZeroRetrain_On_NominalFixed"),
        ):
            row = {"tier": tier, "contrast": lbl}
            for met, sc, key in (
                ("ue_energy_per_completed_task_j", 1.0, "E_comp"),
                ("ue_energy_per_arrived_task_j", 1.0, "E_arr"),
                ("deadline_violation_fraction", 100.0, "V_viol_pp"),
                ("wasted_ue_energy_fraction", 100.0, "W_waste_pp"),
            ):
                row[key] = paired_stats_from_seeds(st25["summary"][tier][pa][met]["seed_means"], st25["summary"][tier][pb][met]["seed_means"], scale=sc)
            abl_contrasts.append(row)

    # ------------------------------------------------------------------
    # 4. Learned Critic vs Feasibility & Greedy Isolation (Static n=25 + Dyn/PHY n=10)
    # ------------------------------------------------------------------
    critic_rows = []
    for scen in ("Normal", "Medium", "High", "Extreme_OOD"):
        for pa, pb, desc in (
            ("Q_Shield_ZeroRetrain", "Greedy_Rule", "Zero-Retrain vs. Greedy-Rule (Oracle)"),
            ("Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
            ("Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Co-Trained vs. Zero-Retrain"),
        ):
            row = {"domain": "Static", "scenario": scen, "pair": desc, "a": pa, "b": pb}
            for met, sc, key in (("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")):
                row[key] = paired_stats_from_seeds(st25["summary"][scen][pa][met]["seed_means"], st25["summary"][scen][pb][met]["seed_means"], scale=sc)
            critic_rows.append(row)
    for scen in ("Medium", "High"):
        for pa, pb, desc in (
            ("Q_Shield_ZeroRetrain", "Q_Shield_NoQ_Aligned", "Zero-Retrain vs. Q-Shield (No-Q Al.)"),
        ):
            row = {"domain": "Static", "scenario": scen, "pair": desc, "a": pa, "b": pb}
            for met, sc, key in (("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")):
                row[key] = paired_stats_from_seeds(st25["summary"][scen][pa][met]["seed_means"], st25["summary"][scen][pb][met]["seed_means"], scale=sc)
            critic_rows.append(row)

    for scen, pa, pb, desc in (
        ("a_day1_validation_burst", "Q_Shield_ZeroRetrain_Oracle", "Greedy_Oracle", "Zero-Retrain (Or.) vs. Greedy (Or.)"),
        ("a_day1_validation_burst", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
        ("R3_AdversarialOsc", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
        ("a_day1_validation_burst", "Q_Shield_CoTrained_Oracle", "Q_Shield_ZeroRetrain_Oracle", "Co-Trained (Or.) vs. Zero-Retrain (Or.)"),
    ):
        row = {"domain": "Dynamic", "scenario": scen, "pair": desc, "a": pa, "b": pb}
        for met, sc, key in (("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")):
            row[key] = paired_stats_from_seeds(dyn3["summary"][scen][pa][met]["seed_means"], dyn3["summary"][scen][pb][met]["seed_means"], scale=sc)
        critic_rows.append(row)

    for scen, pa, pb, desc in (
        ("PHY_Medium", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
        ("PHY_High", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
        ("PHY_Dynamic_Burst", "Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "Co-Trained (EWMA) vs. Zero-Retrain (EWMA)"),
    ):
        row = {"domain": "PHY_MAC", "scenario": scen, "pair": desc, "a": pa, "b": pb}
        for met, sc, key in (("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")):
            row[key] = paired_stats_from_seeds(phy3["summary"][scen][pa][met]["seed_means"], phy3["summary"][scen][pb][met]["seed_means"], scale=sc)
        critic_rows.append(row)

    for dom in ("Static", "Dynamic", "PHY_MAC"):
        sub = [r for r in critic_rows if r["domain"] == dom]
        ae = holm_adjust([r["E_comp"]["exact_signflip_p"] for r in sub])
        av = holm_adjust([r["V_viol_pp"]["exact_signflip_p"] for r in sub])
        for r, pe, pv in zip(sub, ae, av):
            r["E_comp"]["holm_subfamily_sf_p"] = pe
            r["V_viol_pp"]["holm_subfamily_sf_p"] = pv
            r["subfamily_m"] = len(sub)

    # ------------------------------------------------------------------
    # 5. Structural Mismatch & Power-Profile Binary-SafeRL Paired Audit (n=10)
    # ------------------------------------------------------------------
    lowtx_paired = {}
    for prof in ("LowTX_EdgeFriendly", "HighTX_PowerAmp"):
        co_e = pp4["power_profile_sweep"][prof]["tiers"]["Medium"]["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["seed_means"]
        co_v = pp4["power_profile_sweep"][prof]["tiers"]["Medium"]["Q_Shield_CoTrained"]["deadline_violation_fraction"]["seed_means"]
        gr_e = pp4["power_profile_sweep"][prof]["tiers"]["Medium"]["Greedy_Rule"]["ue_energy_per_completed_task_j"]["seed_means"]
        gr_v = pp4["power_profile_sweep"][prof]["tiers"]["Medium"]["Greedy_Rule"]["deadline_violation_fraction"]["seed_means"]
        sa_e = pp4["power_profile_sweep"][prof]["tiers"]["Medium"]["Stress_QECO_Aligned"]["ue_energy_per_completed_task_j"]["seed_means"]
        sa_v = pp4["power_profile_sweep"][prof]["tiers"]["Medium"]["Stress_QECO_Aligned"]["deadline_violation_fraction"]["seed_means"]
        bs_e = dyn_phy5["power_binary_saferl"][prof]["Medium"]["Binary_SafeRL"]["ue_energy_per_completed_task_j"]["seed_means"]
        bs_v = dyn_phy5["power_binary_saferl"][prof]["Medium"]["Binary_SafeRL"]["deadline_violation_fraction"]["seed_means"]
        lowtx_paired[prof] = {
            "vs_Binary_SafeRL": {"E_comp": paired_stats_from_seeds(co_e, bs_e, 1.0), "V_viol_pp": paired_stats_from_seeds(co_v, bs_v, 100.0)},
            "vs_Greedy_Rule": {"E_comp": paired_stats_from_seeds(co_e, gr_e, 1.0), "V_viol_pp": paired_stats_from_seeds(co_v, gr_v, 100.0)},
            "vs_Stress_Aligned": {"E_comp": paired_stats_from_seeds(co_e, sa_e, 1.0), "V_viol_pp": paired_stats_from_seeds(co_v, sa_v, 100.0)},
        }

    struct_paired = {}
    for md in ("stale_3slots_audit", "struct_density_jitter_30", "struct_nonfifo_sjf_edge_jitter"):
        struct_paired[md] = {}
        for st in ("Medium", "High"):
            struct_paired[md][st] = {}
            for cmp_pol in ("Q_Shield_ZeroRetrain", "Binary_SafeRL", "Greedy_Rule"):
                struct_paired[md][st][f"CoTrained_vs_{cmp_pol}"] = {
                    "E_comp": paired_stats_from_seeds(struct5["summary"][md][st]["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["seed_means"], struct5["summary"][md][st][cmp_pol]["ue_energy_per_completed_task_j"]["seed_means"], 1.0),
                    "V_viol_pp": paired_stats_from_seeds(struct5["summary"][md][st]["Q_Shield_CoTrained"]["deadline_violation_fraction"]["seed_means"], struct5["summary"][md][st][cmp_pol]["deadline_violation_fraction"]["seed_means"], 100.0),
                }

    out = {
        "confirmatory_family_m20_n25": conf_rows,
        "f1_global_352_holm_audit_n25": f1_audit_352,
        "exploratory_static_n25": exp_static,
        "clean_ablation_and_fallback_contrasts_n25": abl_contrasts,
        "learned_critic_vs_greedy": critic_rows,
        "lowtx_hightx_paired_n10": lowtx_paired,
        "structural_mismatch_paired_n10": struct_paired,
    }
    (EV5 / "recomputed_stats_v5.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Write ALL LaTeX tables
    _write_tables_v5(st25, par_d, dyn_phy5, struct5, dyn3, phy3, sc3, mm4, edf4, pp4, wsc4, out)

    print("=== V5 STATS RECOMPUTATION COMPLETE ===")
    print(json.dumps(f1_audit_352, indent=2))
    print(f"m=20 Confirmatory (n=25): {n_sig_20_sf}/20 sig, {n_qshield_fav}/20 Q-Shield favor, {n_comp_fav}/20 Comparator favor")


def _write_tables_v5(st25, par_d, dyn_phy5, struct5, dyn3, phy3, sc3, mm4, edf4, pp4, wsc4, out) -> None:
    # --- TABLE III: Fresh n=25 Static Benchmark with E_comp, E_arr, V_viol ---
    t3_pols = [
        ("Original_QECO", "Original QECO (Legacy)"),
        ("Nominal_QECO_Fixed", r"\textbf{Nominal-QECO-Fixed}"),
        ("Always_Local", r"Always-Local ($360.65$\,J)"),
        ("EDF_Crossover", "EDF-Crossover (Classical)"),
        ("EDF_Crossover_WasteMin", "EDF-Crossover + Waste-Min"),
        ("Greedy_Rule", "Greedy-Rule (Oracle)"),
        ("Greedy_Rule_WasteMin", "Greedy-Rule + Waste-Min"),
        ("Stress_QECO_Aligned", "Stress-QECO-Aligned"),
        ("CMDP_DRL", "CMDP-DRL (Adapted)"),
        ("Lyapunov_DPP", "Lyapunov-DPP (Adapted)"),
        ("Binary_SafeRL", "Binary-SafeRL (Adapted)"),
        ("Q_Shield_NoQ_Aligned", "Q-Shield (No-Q Aligned)"),
        ("Q_Shield_ZeroRetrain", r"\textbf{Q-Shield (Zero-Retrain)}"),
        ("Q_Shield_CoTrained", r"\textbf{Q-Shield (Co-Trained)}"),
    ]
    t3 = [
        r"% Auto-generated by publication/recompute_v5_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fresh Post-Lockout Static Benchmark ($n=25$ Disjoint Seeds $\times$ $20$ Episodes): $\bar{E}_{\mathrm{comp}}$ (J/task), $\bar{E}_{\mathrm{arr}}$ (J/task), and Violations $V_{\mathrm{viol}}$ (\%)}",
        r"\label{tab:static_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l ccc ccc ccc ccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Policy}} & \multicolumn{3}{c}{\textbf{Normal ($C=14.0$)}} & \multicolumn{3}{c}{\textbf{Medium ($C=8.49$)}} & \multicolumn{3}{c}{\textbf{High ($C=6.33$)}} & \multicolumn{3}{c}{\textbf{Extreme-OOD ($C=4.50$)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
        r" & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ \\",
        r"\midrule",
    ]
    best_e = {st: min(st25["summary"][st][pk]["ue_energy_per_completed_task_j"]["mean"] for pk, _ in t3_pols if pk in st25["summary"][st]) for st in ("Normal", "Medium", "High", "Extreme_OOD")}
    best_v = {st: min(st25["summary"][st][pk]["deadline_violation_fraction"]["mean"] for pk, _ in t3_pols if pk in st25["summary"][st] and pk != "Always_Local") for st in ("Normal", "Medium", "High", "Extreme_OOD")}
    for pk, plbl in t3_pols:
        if pk in ("Stress_QECO_Aligned", "CMDP_DRL", "Q_Shield_NoQ_Aligned"):
            t3.append(r"\midrule")
        cells = [plbl]
        for st in ("Normal", "Medium", "High", "Extreme_OOD"):
            if pk not in st25["summary"][st]:
                cells.extend(["---", "---", "---"])
                continue
            d = st25["summary"][st][pk]
            is_be = abs(d["ue_energy_per_completed_task_j"]["mean"] - best_e[st]) < 1e-12
            is_bv = abs(d["deadline_violation_fraction"]["mean"] - best_v[st]) < 1e-12
            ec_s = _fmt_msd_b(d["ue_energy_per_completed_task_j"], 1.0, 4) if is_be else _fmt_msd(d["ue_energy_per_completed_task_j"], 1.0, 4)
            ea_s = f"${d['ue_energy_per_arrived_task_j']['mean']:.3f}$"
            vv_s = _fmt_msd_b(d["deadline_violation_fraction"], 100.0, 2) if is_bv else _fmt_msd(d["deadline_violation_fraction"], 100.0, 2)
            cells.extend([ec_s, ea_s, vv_s])
        t3.append(" & ".join(cells) + r" \\")
    t3.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\textwidth}{\scriptsize Energy per arrived task $\bar{E}_{\mathrm{arr}} = \bar{E}_{\mathrm{comp}}(1-V_{\mathrm{viol}})$ exposes drop-induced cheapness (\texttt{Always-Local} uses $0.602$\,J/arrived task only by failing $52.56\%$ of tasks). At Extreme-OOD, \texttt{Co-Trained Q-Shield} expends $0.771$\,J/arrived task vs.\ $0.870$\,J/arrived task for \texttt{Binary-SafeRL} ($-0.0997$\,J/arrived task), trading $+4.26$\,pp violations. Static EWMA rows differ by $<0.002$\,J/task and $<0.03$\,pp from Oracle (archived in supplement).}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table3_v5.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # --- TABLE IV: Clean Stress-Aligned Ablation, 3-Stage Decomposition & Backbone-Agnostic Fallback (n=25) ---
    # Check diffs from st25 directly
    def _dcell(st: str, pa: str, pb: str, dec_e: int = 4) -> str:
        e = paired_stats_from_seeds(st25["summary"][st][pa]["ue_energy_per_completed_task_j"]["seed_means"], st25["summary"][st][pb]["ue_energy_per_completed_task_j"]["seed_means"], 1.0)
        v = paired_stats_from_seeds(st25["summary"][st][pa]["deadline_violation_fraction"]["seed_means"], st25["summary"][st][pb]["deadline_violation_fraction"]["seed_means"], 100.0)
        se = "*" if e["exact_signflip_p"] <= 0.001 else ""
        sv = "*" if v["exact_signflip_p"] <= 0.001 else ""
        return f"${_fmt_signed(e['mean_diff'], dec_e)}{se}$ & ${_fmt_signed(v['mean_diff'], 2)}{sv}$"

    t4 = [
        r"% Auto-generated by publication/recompute_v5_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Clean Ablation on Bug-Free Backbones \& Backbone-Agnostic Fallback ($n=25$ Seeds)}",
        r"\label{tab:decomp}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l cc cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Mechanism / Backbone Contrast}} & \multicolumn{2}{c}{\textbf{Medium ($C=8.49$)}} & \multicolumn{2}{c}{\textbf{High ($C=6.33$)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & $\Delta\bar{E}_{\mathrm{comp}}$ (J/task) & $\Delta V$ (pp) & $\Delta\bar{E}_{\mathrm{comp}}$ (J/task) & $\Delta V$ (pp) \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{\textbf{Part A: Three-Stage Reference Decomposition}}} \\",
        f"Bug+Arch Fix (Nom.-Fixed $-$ Orig.) & {_dcell('Medium', 'Nominal_QECO_Fixed', 'Original_QECO')} & {_dcell('High', 'Nominal_QECO_Fixed', 'Original_QECO')} \\\\",
        f"Stress Curric.\\ (Stress-Al.\\ $-$ Nom.-Fixed) & {_dcell('Medium', 'Stress_QECO_Aligned', 'Nominal_QECO_Fixed')} & {_dcell('High', 'Stress_QECO_Aligned', 'Nominal_QECO_Fixed')} \\\\",
        f"Q-Shield Total (Co-Tr.\\ $-$ Stress-Al.) & {_dcell('Medium', 'Q_Shield_CoTrained', 'Stress_QECO_Aligned')} & {_dcell('High', 'Q_Shield_CoTrained', 'Stress_QECO_Aligned')} \\\\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{\textbf{Part B: Clean Ladder Built on Bug-Free Stress-Aligned}}} \\",
        f"S1$-$S0: Feas.\\ Screen ($+$Feas $-$ Stress-Al.) & {_dcell('Medium', 'Abl_Feas_Only', 'Stress_QECO_Aligned')} & {_dcell('High', 'Abl_Feas_Only', 'Stress_QECO_Aligned')} \\\\",
        f"S2$-$S1: Waste-Min Fallback ($+$Fallb.\\ $-$ Feas) & {_dcell('Medium', 'Abl_Waste_Fallback', 'Abl_Feas_Only')} & {_dcell('High', 'Abl_Waste_Fallback', 'Abl_Feas_Only')} \\\\",
        f"S4$-$S3: Co-Trained $Q$ (Co-Tr.\\ $-$ No-Q Al.) & {_dcell('Medium', 'Q_Shield_CoTrained', 'Q_Shield_NoQ_Aligned')} & {_dcell('High', 'Q_Shield_CoTrained', 'Q_Shield_NoQ_Aligned')} \\\\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{\textbf{Part C: Backbone-Agnostic Waste-Min Fallback}}} \\",
        f"EDF-Cross.\\ $+$ Fallback ($+$WM $-$ EDF) & {_dcell('Medium', 'EDF_Crossover_WasteMin', 'EDF_Crossover')} & {_dcell('High', 'EDF_Crossover_WasteMin', 'EDF_Crossover')} \\\\",
        f"Greedy-Rule $+$ Fallback ($+$WM $-$ Greedy) & {_dcell('Medium', 'Greedy_Rule_WasteMin', 'Greedy_Rule')} & {_dcell('High', 'Greedy_Rule_WasteMin', 'Greedy_Rule')} \\\\",
        f"Zero-Retr.\\ on Nom.-Fixed ($+$QS $-$ Nom.-Fix.) & {_dcell('Medium', 'ZeroRetrain_On_NominalFixed', 'Nominal_QECO_Fixed')} & {_dcell('High', 'ZeroRetrain_On_NominalFixed', 'Nominal_QECO_Fixed')} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\columnwidth}{\scriptsize $^*$Exact two-sided sign-flip $p_{\mathrm{sf}}<0.001$ ($n=25$ fresh seeds; $\min p_{\mathrm{sf}}=5.96\times 10^{-8}$). Note: S3 ($+$Edge Bal.\\ $\lambda_{\mathrm{bal}}=0.06$) matches S2 to $0.0000$\,J/task because Stage~2 idle-energy estimation already prices shared-server congestion.}",
        r"\end{table}",
    ]
    (ROOT / "generated_table4_v5.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # --- TABLE V: n=25 Confirmatory (m=20) vs. Global F1 (352-Contrast Holm!) ---
    conf_idx = {(r["tier"], r["comparator"], r["metric"]): r for r in out["confirmatory_family_m20_n25"]}
    comp_tex = {
        "Nominal_QECO_Fixed": r"\textbf{Nominal-QECO-Fixed}",
        "Stress_QECO_Aligned": "Stress-QECO-Aligned",
        "Greedy_Rule": "Greedy-Rule (Oracle)",
        "Binary_SafeRL": "Binary-SafeRL (Adapted)",
        "Q_Shield_NoQ_Aligned": "Q-Shield (No-Q Aligned)",
        "EDF_Crossover": "EDF-Crossover (Classical)",
        "CMDP_DRL": "CMDP-DRL (Adapted)",
        "Lyapunov_DPP": "Lyapunov-DPP (Adapted)",
        "Q_Shield_ZeroRetrain": "Q-Shield (Zero-Retrain)",
        "Always_Local": r"Always-Local ($0.602$\,J/arr.)",
    }
    t5 = [
        r"% Auto-generated by publication/recompute_v5_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Post-Lockout Paired Inference for Co-Trained Q-Shield ($n=25$ Fresh Seeds): Pre-Specified Confirmatory ($m_{\mathrm{conf}}=20$) \& $352$-Contrast $F1$ Audit}",
        r"\label{tab:paired_f1}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c c c}",
        r"\toprule",
        r"\textbf{Tier} & \textbf{Comparison (Co-Trained vs.\ Baseline)} & $\Delta\bar{E}_{\mathrm{comp}}$ [95\% CI] (J/task) & $d_z$ & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{H,20,sf}}$ & $\Delta V_{\mathrm{viol}}$ [95\% CI] (pp) & $d_z$ & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{H,20,sf}}$ \\",
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{\textbf{Part A: Confirmatory Family ($m_{\mathrm{conf}}=20$; exact $2^{25}$ sign-flip Holm; $20/20$ sig., $17/20$ Q-Shield favor, $3/20$ Comparator favor)}}} \\",
    ]
    for tier in ("Medium", "High"):
        for pk in ("Nominal_QECO_Fixed", "Stress_QECO_Aligned", "Greedy_Rule", "Binary_SafeRL", "Q_Shield_NoQ_Aligned"):
            re = conf_idx[(tier, pk, "E_comp")]
            rv = conf_idx[(tier, pk, "V_viol_pp")]
            de_s = f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)}"
            dv_s = f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)}"
            note_e = r"$^{\dagger}$" if re["mean_diff"] > 0 else ""
            note_v = r"$^{\dagger}$" if rv["mean_diff"] > 0 else ""
            t5.append(
                f"{tier} & vs.\\ {comp_tex[pk]} & {de_s}{note_e} & ${_fmt_signed(re['cohens_dz'], 2)}$ & {_fmt_p_sci(re['exact_signflip_p'])} & {_fmt_p_holm(re['holm_confirmatory_m20_sf_p'])} & "
                f"{dv_s}{note_v} & ${_fmt_signed(rv['cohens_dz'], 2)}$ & {_fmt_p_sci(rv['exact_signflip_p'])} & {_fmt_p_holm(rv['holm_confirmatory_m20_sf_p'])} \\\\"
            )
    t5.append(r"\midrule")
    t5.append(r"\multicolumn{10}{l}{\textit{\textbf{Part B: Full-$F1$ Global Holm-Audited Exploratory Contrasts ($m_{F1}=352$ across $4$ tiers $\times$ $4$ metrics $\times$ $22$ contrasts; $n=25$ fresh seeds)}}} \\")
    for row in out["exploratory_static_n25"]:
        re, rv = row["E_comp"], row["V_viol_pp"]
        tstr = "Ext.-OOD" if row["tier"] == "Extreme_OOD" else row["tier"]
        de_s = f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)}"
        dv_s = f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)}"
        he = _fmt_p_holm(re["holm352_sf_p"]) if "holm352_sf_p" in re else _fmt_p_sci(re["exact_signflip_p"])
        hv = _fmt_p_holm(rv["holm352_sf_p"]) if "holm352_sf_p" in rv else _fmt_p_sci(rv["exact_signflip_p"])
        t5.append(
            f"{tstr} & vs.\\ {comp_tex[row['pb']]} & {de_s} & ${_fmt_signed(re['cohens_dz'], 2)}$ & {_fmt_p_sci(re['exact_signflip_p'])} & {he} & "
            f"{dv_s} & ${_fmt_signed(rv['cohens_dz'], 2)}$ & {_fmt_p_sci(rv['exact_signflip_p'])} & {hv} \\\\"
        )
    f1a = out["f1_global_352_holm_audit_n25"]
    t5.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        rf"\parbox{{\textwidth}}{{\scriptsize Part~A uses exact $2^{{25}}$ sign-flip tests ($\min p=5.96\times 10^{{-8}}$): $20/20$ reach significance under $m_{{\mathrm{{conf}}}}=20$ Holm, with $17/20$ in Co-Trained Q-Shield's favor and $3/20$ ($^\dagger$) in comparators' favor (No-Q lower energy at Medium/High; Binary-SafeRL lower violations at High). Part~B shows $p_{{\mathrm{{H,352,sf}}}}$ over the full $352$-contrast $F1$ family ({f1a['signflip_holm352_rejections_alpha05']}/352 exact sign-flip and {f1a['parametric_t_holm352_rejections_alpha05']}/352 parametric-$t$ rejections at $\alpha=0.05$).}}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table5_v5.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")

    # --- TABLE VI: Learned Critic Isolation (n=25 Static + n=10 Dyn/PHY) ---
    cmap = {(r["domain"], r["scenario"], r["a"], r["b"]): r for r in out["learned_critic_vs_greedy"]}
    t6 = [
        r"% Auto-generated by publication/recompute_v5_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Paired Isolation of Learned Critic Value vs.\ Feasibility Screening and Greedy Rules (Static $n=25$ Seeds; Dynamic/PHY $n=10$ Seeds)}",
        r"\label{tab:critic_vs_greedy}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c}",
        r"\toprule",
        r"\textbf{Paired Contrast} & \textbf{Condition} & $\Delta\bar{E}_{\mathrm{comp}}$ [95\% CI] (J/task) & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{Holm,sub}}$ & $\Delta V_{\mathrm{viol}}$ [95\% CI] (pp) & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{Holm,sub}}$ \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{\textbf{Static Stress Family ($n=25$ fresh seeds; $m_{\mathrm{stat}}=14$ contrasts per metric)}}} \\",
    ]
    scen_lbl = {
        "Normal": r"Static Normal ($14.0$)", "Medium": r"Static Medium ($8.49$)", "High": r"Static High ($6.33$)", "Extreme_OOD": r"Static Ext.-OOD ($4.50$)",
        "a_day1_validation_burst": r"Dyn.\ \texttt{a\_day1} ($n=10$)", "R3_AdversarialOsc": r"Dyn.\ \texttt{R3} ($n=10$)",
        "PHY_Medium": r"PHY Med $-80$\,dBm ($n=10$)", "PHY_High": r"PHY High $-73$\,dBm ($n=10$)", "PHY_Dynamic_Burst": r"PHY Burst ($n=10$)",
    }
    st_keys = [
        ("Static", "Normal", "Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Static", "Medium", "Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Static", "High", "Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Static", "Extreme_OOD", "Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Static", "Medium", "Q_Shield_ZeroRetrain", "Q_Shield_NoQ_Aligned"),
        ("Static", "High", "Q_Shield_ZeroRetrain", "Q_Shield_NoQ_Aligned"),
        None,
        ("Static", "Normal", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"),
        ("Static", "Medium", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"),
        ("Static", "High", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"),
        ("Static", "Extreme_OOD", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"),
        ("Static", "Normal", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
        ("Static", "Medium", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
        ("Static", "High", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
        ("Static", "Extreme_OOD", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
    ]
    for item in st_keys:
        if item is None:
            t6.append(r"\midrule")
            continue
        r = cmap[item]
        re, rv = r["E_comp"], r["V_viol_pp"]
        t6.append(
            f"{r['pair']} & {scen_lbl[item[1]]} & "
            f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)} & {_fmt_p_sci(re['exact_signflip_p'])} & {_fmt_p_holm(re['holm_subfamily_sf_p'])} & "
            f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)} & {_fmt_p_sci(rv['exact_signflip_p'])} & {_fmt_p_holm(rv['holm_subfamily_sf_p'])} \\\\"
        )
    t6.append(r"\midrule")
    t6.append(r"\multicolumn{8}{l}{\textit{\textbf{Dynamic Bursts ($n=10$, $m_{\mathrm{dyn}}=4$, superscript d) \& $5.2$\,GHz PHY/MAC ($n=10$, $m_{\mathrm{phy}}=3$, superscript p)}}} \\")
    for dom, sc, pa, pb, tag in (
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_ZeroRetrain_Oracle", "Greedy_Oracle", "d"),
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "d"),
        ("Dynamic", "R3_AdversarialOsc", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "d"),
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_CoTrained_Oracle", "Q_Shield_ZeroRetrain_Oracle", "d"),
        ("PHY_MAC", "PHY_Medium", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "p"),
        ("PHY_MAC", "PHY_High", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "p"),
        ("PHY_MAC", "PHY_Dynamic_Burst", "Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "p"),
    ):
        r = cmap[(dom, sc, pa, pb)]
        re, rv = r["E_comp"], r["V_viol_pp"]
        t6.append(
            f"{r['pair']} & {scen_lbl[sc]} & "
            f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)} & {_fmt_p_sci(re['exact_signflip_p'])} & {_fmt_p_holm(re['holm_subfamily_sf_p'])}$^{{\\mathrm{{{tag}}}}}$ & "
            f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)} & {_fmt_p_sci(rv['exact_signflip_p'])} & {_fmt_p_holm(rv['holm_subfamily_sf_p'])}$^{{\\mathrm{{{tag}}}}}$ \\\\"
        )
    t6.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\textwidth}{\scriptsize Static rows use exact $2^{25}$ sign-flip Holm ($m_{\mathrm{stat}}=14$ per metric); Dynamic ($^{\mathrm{d}}m_{\mathrm{dyn}}=4$) and PHY/MAC ($^{\mathrm{p}}m_{\mathrm{phy}}=3$) rows use $n=10$ exact sign-flip Holm. Note how aligned Stage~2 screening + waste-min fallback renders \texttt{Zero-Retrain vs.\ No-Q Al.}\ small ($\Delta V=-0.60$\,pp Med, $-0.12$\,pp High), while Co-Trained $Q$-guidance provides the $-2.06$\,pp High violation improvement.}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table6_v5.tex").write_text("\n".join(t6) + "\n", encoding="utf-8")

    # --- TABLE VII: Structural & Parameter Mismatch + Stale Mechanism Audit (n=10) ---
    sm = mm4["summary"]
    s5 = struct5["summary"]
    t7 = [
        r"% Auto-generated by publication/recompute_v5_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Parameter Mismatch, Structural Perturbations ($\pm 30\%$ Density Jitter, Non-FIFO SJF), \& Stale Telemetry ($n=10$ Seeds)}",
        r"\label{tab:ablation_mismatch}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l cc cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Mismatch Condition (Policy)}} & \multicolumn{2}{c}{\textbf{Medium ($C=8.49$)}} & \multicolumn{2}{c}{\textbf{High ($C=6.33$)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) \\",
        r"\midrule",
        rf"Nominal Param.\ Mismatch Ref.\ (Co-Tr.) & {_fmt_msd(sm['edge_cap_scale']['1.00x']['Medium']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(sm['edge_cap_scale']['1.00x']['Medium']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(sm['edge_cap_scale']['1.00x']['High']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(sm['edge_cap_scale']['1.00x']['High']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Param: $\hat{{C}}_e=0.5\times$ (Co-Tr.) & {_fmt_msd(sm['edge_cap_scale']['0.50x']['Medium']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(sm['edge_cap_scale']['0.50x']['Medium']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(sm['edge_cap_scale']['0.50x']['High']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(sm['edge_cap_scale']['0.50x']['High']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Param: $\Delta m_e=+4$ (Co-Tr.) & {_fmt_msd(sm['concurrency_delta']['+4']['Medium']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(sm['concurrency_delta']['+4']['Medium']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(sm['concurrency_delta']['+4']['High']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(sm['concurrency_delta']['+4']['High']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Stale Queues: $3$ slots (Co-Tr., $71.9\%$ loc.) & {_fmt_msd(s5['stale_3slots_audit']['Medium']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['stale_3slots_audit']['Medium']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(s5['stale_3slots_audit']['High']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['stale_3slots_audit']['High']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Stale Queues: $3$ slots (Zero-R., $89.1\%$ loc.) & {_fmt_msd(s5['stale_3slots_audit']['Medium']['Q_Shield_ZeroRetrain']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['stale_3slots_audit']['Medium']['Q_Shield_ZeroRetrain']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(s5['stale_3slots_audit']['High']['Q_Shield_ZeroRetrain']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['stale_3slots_audit']['High']['Q_Shield_ZeroRetrain']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Stale Queues: $3$ slots (Binary-SafeRL, $65.1\%$ loc.) & {_fmt_msd(s5['stale_3slots_audit']['Medium']['Binary_SafeRL']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['stale_3slots_audit']['Medium']['Binary_SafeRL']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(s5['stale_3slots_audit']['High']['Binary_SafeRL']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['stale_3slots_audit']['High']['Binary_SafeRL']['deadline_violation_fraction'], 100.0, 2)} \\",
        r"\midrule",
        rf"Struct: $\pm 30\%$ Density Jitter (Co-Tr.) & {_fmt_msd(s5['struct_density_jitter_30']['Medium']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_density_jitter_30']['Medium']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(s5['struct_density_jitter_30']['High']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_density_jitter_30']['High']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Struct: $\pm 30\%$ Density Jitter (Zero-R.) & {_fmt_msd(s5['struct_density_jitter_30']['Medium']['Q_Shield_ZeroRetrain']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_density_jitter_30']['Medium']['Q_Shield_ZeroRetrain']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(s5['struct_density_jitter_30']['High']['Q_Shield_ZeroRetrain']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_density_jitter_30']['High']['Q_Shield_ZeroRetrain']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Struct: $\pm 30\%$ Density Jitter (Binary-SafeRL) & {_fmt_msd(s5['struct_density_jitter_30']['Medium']['Binary_SafeRL']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_density_jitter_30']['Medium']['Binary_SafeRL']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(s5['struct_density_jitter_30']['High']['Binary_SafeRL']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_density_jitter_30']['High']['Binary_SafeRL']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Struct: Non-FIFO SJF+Edge Jitter (Co-Tr.) & {_fmt_msd(s5['struct_nonfifo_sjf_edge_jitter']['Medium']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_nonfifo_sjf_edge_jitter']['Medium']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(s5['struct_nonfifo_sjf_edge_jitter']['High']['Q_Shield_CoTrained']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_nonfifo_sjf_edge_jitter']['High']['Q_Shield_CoTrained']['deadline_violation_fraction'], 100.0, 2)} \\",
        rf"Struct: Non-FIFO SJF+Edge Jitter (Zero-R.) & {_fmt_msd(s5['struct_nonfifo_sjf_edge_jitter']['Medium']['Q_Shield_ZeroRetrain']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_nonfifo_sjf_edge_jitter']['Medium']['Q_Shield_ZeroRetrain']['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(s5['struct_nonfifo_sjf_edge_jitter']['High']['Q_Shield_ZeroRetrain']['ue_energy_per_completed_task_j'])} & {_fmt_msd(s5['struct_nonfifo_sjf_edge_jitter']['High']['Q_Shield_ZeroRetrain']['deadline_violation_fraction'], 100.0, 2)} \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (ROOT / "generated_table7_v5.tex").write_text("\n".join(t7) + "\n", encoding="utf-8")

    # --- TABLE VIII: Dynamic Smart-Factory Traces (WITH Nominal-QECO-Fixed!) ---
    dyn_scs = ["a_day1_validation_burst", "s_day1_validation_burst", "R1_StepDrop", "R3_AdversarialOsc"]
    t8_pols = [
        ("Nominal_QECO_Fixed", r"\textbf{Nominal-QECO-Fixed}"),
        ("EDF_Crossover", "EDF-Crossover (Classical)"),
        ("Greedy_Oracle", "Greedy-Rule (Oracle)"),
        ("Stress_QECO_Aligned_Oracle", "Stress-Aligned"),
        ("CMDP_DRL_Oracle", "CMDP-DRL (Oracle)"),
        ("Lyapunov_DPP_Oracle", "Lyapunov-DPP (Oracle)"),
        ("Binary_SafeRL_Oracle", "Binary-SafeRL (Oracle)"),
        ("Q_Shield_ZeroRetrain_Oracle", r"\textbf{Q-Shield Zero-R.\ (Or.)}"),
        ("Q_Shield_CoTrained_Oracle", r"\textbf{Q-Shield Co-Tr.\ (Or.)}"),
        ("Q_Shield_ZeroRetrain_EWMA", "Q-Shield Zero-R.\\ (EWMA)"),
        ("Q_Shield_CoTrained_EWMA", "Q-Shield Co-Tr.\\ (EWMA)"),
    ]
    t8 = [
        r"% Auto-generated by publication/recompute_v5_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Dynamic Smart-Factory Traces \& Non-Stationary Stressors ($n=10$ Seeds): $\bar{E}_{\mathrm{comp}}$ (J/task) and Violations (\%)}",
        r"\label{tab:dynamic}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{0.6pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}} l cc cc cc cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Policy}} & \multicolumn{2}{c}{\texttt{a\_day1} Burst} & \multicolumn{2}{c}{\texttt{s\_day1} Burst} & \multicolumn{2}{c}{\texttt{R1} Step-Drop} & \multicolumn{2}{c}{\texttt{R3} Adv.\ Osc.} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) \\",
        r"\midrule",
    ]
    for pk, plbl in t8_pols:
        cells = [plbl]
        for sc in dyn_scs:
            if pk == "Nominal_QECO_Fixed":
                d = dyn_phy5["dynamic_nominal_fixed"][sc]["Nominal_QECO_Fixed"]
            elif pk == "EDF_Crossover":
                d = edf4["dynamic_summary"][sc]
            else:
                d = dyn3["summary"][sc][pk]
            b_e = min(
                (dyn_phy5["dynamic_nominal_fixed"][sc]["Nominal_QECO_Fixed"]["ue_energy_per_completed_task_j"]["mean"],
                 dyn3["summary"][sc]["Q_Shield_ZeroRetrain_Oracle"]["ue_energy_per_completed_task_j"]["mean"],
                 dyn3["summary"][sc]["Q_Shield_CoTrained_Oracle"]["ue_energy_per_completed_task_j"]["mean"],
                 dyn3["summary"][sc]["Q_Shield_ZeroRetrain_EWMA"]["ue_energy_per_completed_task_j"]["mean"])
            )
            b_v = min(
                dyn3["summary"][sc][p]["deadline_violation_fraction"]["mean"]
                for p in ("Lyapunov_DPP_Oracle", "Binary_SafeRL_Oracle", "Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_EWMA")
            )
            ec = _fmt_msd_b(d["ue_energy_per_completed_task_j"], 1.0, 4) if abs(d["ue_energy_per_completed_task_j"]["mean"] - b_e) < 1e-12 else _fmt_msd(d["ue_energy_per_completed_task_j"], 1.0, 4)
            vv = _fmt_msd_b(d["deadline_violation_fraction"], 100.0, 2) if abs(d["deadline_violation_fraction"]["mean"] - b_v) < 1e-12 else _fmt_msd(d["deadline_violation_fraction"], 100.0, 2)
            cells.extend([ec, vv])
        t8.append(" & ".join(cells) + r" \\")
    t8.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table8_v5.tex").write_text("\n".join(t8) + "\n", encoding="utf-8")

    # --- TABLE IX: Branch A2 5.2 GHz PHY/MAC (WITH Nominal-QECO-Fixed, Non-Neural No-Q Raw CSI, & PHY_Benign!) ---
    ptiers = ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]
    t9_rows = [
        ("Nominal_QECO_Fixed_EWMA", r"\textbf{Nominal-QECO-Fixed (EWMA)}", "v5"),
        ("Greedy_Rule_EWMA", "Greedy-Rule (EWMA)", "v3"),
        ("Stress_QECO_Aligned_EWMA", "Stress-Aligned (EWMA)", "v3"),
        ("CMDP_DRL_EWMA", "CMDP-DRL (EWMA)", "v3"),
        ("Lyapunov_DPP_EWMA", "Lyapunov-DPP (EWMA)", "v3"),
        ("Binary_SafeRL_EWMA", "Binary-SafeRL (EWMA)", "v3"),
        ("Q_Shield_NoQ_Aligned_EWMA", "Q-Shield No-Q Al.\\ (EWMA)", "v5"),
        ("Q_Shield_ZeroRetrain_EWMA", r"\textbf{Zero-Retrain (EWMA)}", "v3"),
        ("Q_Shield_CoTrained_EWMA", r"\textbf{Co-Trained (EWMA)}", "v3"),
        None,
        ("Q_Shield_CoTrained_OraclePHY", "Co-Trained (Raw CSI Subst.)", "v3"),
        ("Q_Shield_NoQ_Aligned_RawCSI", "Q-Shield No-Q Al.\\ (Raw CSI)", "v5"),
        ("Greedy_Rule_RawCSI", "Greedy-Rule (Raw CSI)", "v5"),
    ]
    t9 = [
        r"% Auto-generated by publication/recompute_v5_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Branch~A2: Stochastic $5.2$\,GHz Wireless PHY/MAC Validation ($n=10$ Seeds, Mean $\pm$ SD): $\bar{E}_{\mathrm{comp}}$ (J/task), Violations (\%), and ARQ Drops}",
        r"\label{tab:phy_mac}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l cc cc cc cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Policy}} & \multicolumn{2}{c}{\textbf{Normal ($-92$\,dBm)}} & \multicolumn{2}{c}{\textbf{Medium ($-80$\,dBm)}} & \multicolumn{2}{c}{\textbf{High ($-73$\,dBm)}} & \multicolumn{2}{c}{\textbf{Dynamic Burst}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & J/task & Viol\% (Drops) & J/task & Viol\% (Drops) & J/task & Viol\% (Drops) & J/task & Viol\% (Drops) \\",
        r"\midrule",
    ]
    for item in t9_rows:
        if item is None:
            t9.append(r"\midrule")
            continue
        pk, plbl, src_tag = item
        cells = [plbl]
        for tr in ptiers:
            d = dyn_phy5["phy_mac_additions"][tr][pk] if src_tag == "v5" else phy3["summary"][tr][pk]
            b_e = min(phy3["summary"][tr]["Q_Shield_ZeroRetrain_EWMA"]["ue_energy_per_completed_task_j"]["mean"], phy3["summary"][tr]["Q_Shield_CoTrained_EWMA"]["ue_energy_per_completed_task_j"]["mean"])
            b_v = min(phy3["summary"][tr][p]["deadline_violation_fraction"]["mean"] for p in ("Q_Shield_ZeroRetrain_EWMA", "Q_Shield_CoTrained_EWMA", "Lyapunov_DPP_EWMA"))
            ec = _fmt_msd_b(d["ue_energy_per_completed_task_j"], 1.0, 4) if abs(d["ue_energy_per_completed_task_j"]["mean"] - b_e) < 1e-12 else _fmt_msd(d["ue_energy_per_completed_task_j"], 1.0, 4)
            dr = d["arq_drops_per_ep"]["mean"]
            vv = _fmt_msd_b(d["deadline_violation_fraction"], 100.0, 2) if abs(d["deadline_violation_fraction"]["mean"] - b_v) < 1e-12 else _fmt_msd(d["deadline_violation_fraction"], 100.0, 2)
            cells.extend([ec, f"{vv} (${dr:.1f}$)"])
        t9.append(" & ".join(cells) + r" \\")
    pb = dyn_phy5["phy_mac_additions"]["PHY_Benign"]
    t9.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        rf"\parbox{{\textwidth}}{{\scriptsize Note: Legacy \texttt{{Original QECO}} ($3.59$--$4.26$\,J/task, $79.17\%$--$82.42\%$ violations from queue overwrite bug) is replaced by primary nominal baseline \texttt{{Nominal-QECO-Fixed}}. Calibration check under \texttt{{PHY\_Benign}} ($-100$\,dBm, $d\le 35$\,m, $-95$\,dBm leakage): \texttt{{Co-Trained EWMA}} attains ${pb['Q_Shield_CoTrained_EWMA']['ue_energy_per_completed_task_j']['mean']:.4f}$\,J/task and ${pb['Q_Shield_CoTrained_EWMA']['deadline_violation_fraction']['mean']*100:.2f}\%$ violations ($0.0$ ARQ drops) vs.\ \texttt{{Nominal-QECO-Fixed}} ${pb['Nominal_QECO_Fixed_EWMA']['ue_energy_per_completed_task_j']['mean']:.4f}$\,J/task, ${pb['Nominal_QECO_Fixed_EWMA']['deadline_violation_fraction']['mean']*100:.2f}\%$. Paired $F5$ Med: \texttt{{Co-Tr.\ EWMA vs.\ Binary-SafeRL / Greedy}} $\Delta\bar{{E}}_{{\mathrm{{comp}}}}=-0.1194$ $[-0.1435,-0.0954]$/$-0.0103$ ($p_{{\mathrm{{sf}}}}=0.0020$), $\Delta V=-1.79$/$-1.01$\,pp ($p_{{\mathrm{{sf}}}}=0.0020$).}}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table9_v5.tex").write_text("\n".join(t9) + "\n", encoding="utf-8")

    # --- TABLE X: Hardware Power Sensitivity (with Binary-SafeRL & Fixed Holm), Scalability, Arrival/Deadline Sweeps ---
    lt_p = out["lowtx_hightx_paired_n10"]
    lt_s = pp4["power_profile_sweep"]
    lt_b = dyn_phy5["power_binary_saferl"]
    sp_p = wsc4["scalability_workload_paired"]

    def _p3(lbl: str, src_dict: dict, bs_src: dict, paired_str: str) -> str:
        g = src_dict["Greedy_Rule"]
        c = src_dict["Q_Shield_CoTrained"]
        b = bs_src["Binary_SafeRL"]
        be_g = g["ue_energy_per_completed_task_j"]["mean"] <= min(b["ue_energy_per_completed_task_j"]["mean"], c["ue_energy_per_completed_task_j"]["mean"]) + 1e-12
        be_c = c["ue_energy_per_completed_task_j"]["mean"] <= min(b["ue_energy_per_completed_task_j"]["mean"], g["ue_energy_per_completed_task_j"]["mean"]) + 1e-12
        bv_b = b["deadline_violation_fraction"]["mean"] <= min(g["deadline_violation_fraction"]["mean"], c["deadline_violation_fraction"]["mean"]) + 1e-12
        bv_c = c["deadline_violation_fraction"]["mean"] <= min(g["deadline_violation_fraction"]["mean"], b["deadline_violation_fraction"]["mean"]) + 1e-12
        ge = _fmt_msd_b(g["ue_energy_per_completed_task_j"], 1.0, 4) if be_g else _fmt_msd(g["ue_energy_per_completed_task_j"], 1.0, 4)
        gv = _fmt_msd(g["deadline_violation_fraction"], 100.0, 2)
        be = _fmt_msd(b["ue_energy_per_completed_task_j"], 1.0, 4)
        bv = _fmt_msd_b(b["deadline_violation_fraction"], 100.0, 2) if bv_b else _fmt_msd(b["deadline_violation_fraction"], 100.0, 2)
        ce = _fmt_msd_b(c["ue_energy_per_completed_task_j"], 1.0, 4) if be_c else _fmt_msd(c["ue_energy_per_completed_task_j"], 1.0, 4)
        cv = _fmt_msd_b(c["deadline_violation_fraction"], 100.0, 2) if bv_c else _fmt_msd(c["deadline_violation_fraction"], 100.0, 2)
        return f"{lbl} & {ge} & {gv} & {be} & {bv} & {ce} & {cv} & {paired_str} \\\\"

    t10 = [
        r"% Auto-generated by publication/recompute_v5_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Hardware Power Sensitivity, Cell Scalability ($N_{\mathrm{UE}},N_{\mathrm{edge}}$), and Arrival/Deadline Sweeps ($n=10$ Seeds, Mean $\pm$ SD, Exploratory)}",
        r"\label{tab:scale_work}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l cc cc cc l}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Scenario (Medium $C=8.49$)}} & \multicolumn{2}{c}{\textbf{Greedy-Rule}} & \multicolumn{2}{c}{\textbf{Binary-SafeRL}} & \multicolumn{2}{c}{\textbf{Q-Shield Co-Trained}} & \multirow{2}{*}{\textbf{Paired Co-Tr.\ vs.\ Baseline ($p_{\mathrm{sf}}$ / $p_{\mathrm{H,5}}$)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r" & $\bar{E}_{\mathrm{comp}}$ & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ & Viol (\%) & \\",
        r"\midrule",
        _p3(r"Power: Low-TX ($P_{\mathrm{tx}}=1.2$\,W)", lt_s["LowTX_EdgeFriendly"]["tiers"]["Medium"], lt_b["LowTX_EdgeFriendly"]["Medium"],
            rf"vs.\ SafeRL: $\Delta\bar{{E}}={_fmt_signed(lt_p['LowTX_EdgeFriendly']['vs_Binary_SafeRL']['E_comp']['mean_diff'], 4)}$, $\Delta V={_fmt_signed(lt_p['LowTX_EdgeFriendly']['vs_Binary_SafeRL']['V_viol_pp']['mean_diff'], 2)}$ ($p_{{\mathrm{{sf}}}}=0.0020$)"),
        _p3(r"Power: High-TX ($P_{\mathrm{tx}}=3.5$\,W)", lt_s["HighTX_PowerAmp"]["tiers"]["Medium"], lt_b["HighTX_PowerAmp"]["Medium"],
            rf"vs.\ Stress-Al.: $\Delta\bar{{E}}={_fmt_signed(lt_p['HighTX_PowerAmp']['vs_Stress_Aligned']['E_comp']['mean_diff'], 4)}$ ($p_{{\mathrm{{sf}}}}=0.0020$)"),
        r"\midrule",
    ]
    for grp, key, lbl, cmp_mode in (
        ("scale", "UE20_E2", r"Baseline: $(20,2)$, $p_{\mathrm{arr}}=0.30$, $D_{\max}=10$", "Binary_SafeRL"),
        ("scale", "UE40_E4", r"Scale: $(40,4)^\dagger$", "Binary_SafeRL"),
        ("scale", "UE60_E6", r"Scale: $(60,6)^\dagger$", "Binary_SafeRL"),
        ("scale", "UE40_E2", r"Scale: $(40,2)$ Bottleneck", "Binary_SafeRL"),
        ("arrival", "p_0.20", r"Arrival: Light ($p_{\mathrm{arr}}=0.20$)", "Greedy_Rule"),
        ("arrival", "p_0.45", r"Arrival: Heavy ($p_{\mathrm{arr}}=0.45$)", "Binary_SafeRL"),
        ("deadline", "Dmax_8", r"Deadline: Tight ($D_{\max}=8$)", "Binary_SafeRL"),
        ("deadline", "Dmax_14", r"Deadline: Relaxed ($D_{\max}=14$)", "Greedy_Rule"),
    ):
        if key == "p_0.20":
            t10.append(r"\midrule")
        sd = sc3["summary"][grp][key]["Medium"]
        pd_block = sp_p[grp][key]["Medium"][f"CoTrained_vs_{cmp_mode}"]
        de = pd_block["ue_energy_per_completed_task_j"]
        dv = pd_block["deadline_violation_fraction"]
        clbl = "Greedy" if cmp_mode == "Greedy_Rule" else "SafeRL"
        pstr = rf"vs.\ {clbl}: $\Delta\bar{{E}}={_fmt_signed(de['mean'], 4)}$ (${de['holm_sf_subfamily_p']:.4f}$), $\Delta V={_fmt_signed(dv['mean']*100, 2)}$ (${dv['holm_sf_subfamily_p']:.4f}$)"
        t10.append(_p3(lbl, sd, sd, pstr))
    t10.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        rf"\parbox{{\textwidth}}{{\scriptsize $^\dagger$Stage~1 uses zero-shot top-2 server projection while Stage~2 screens all $N_{{\mathrm{{edge}}}}$ servers natively. Here $p_{{\mathrm{{H,5}}}}$ adjusts across the $m=5$ scenario comparators at $n=10$ (yielding $5 \times 0.00195 = 0.0098$), distinct from Table~\ref{{tab:paired_f1}}'s $n=25$, $m_{{\mathrm{{conf}}}}=20$ primary confirmatory family. On \texttt{{Low-TX}}, \texttt{{Co-Trained}} reduces energy by ${lt_p['LowTX_EdgeFriendly']['vs_Binary_SafeRL']['E_comp']['mean_diff']:+.4f}$\,J/task vs.\ \texttt{{Binary-SafeRL}} (${lt_p['LowTX_EdgeFriendly']['vs_Greedy_Rule']['E_comp']['mean_diff']:+.4f}$\,J/task vs.\ \texttt{{Greedy}}), whereas \texttt{{Binary-SafeRL}} achieves $-{lt_p['LowTX_EdgeFriendly']['vs_Binary_SafeRL']['V_viol_pp']['mean_diff']:.2f}$\,pp lower violations ($11.01\%$ vs.\ $12.32\%$).}}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table10_v5.tex").write_text("\n".join(t10) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
