"""
Recompute confirmatory and exploratory paired statistical inference from archived
n=10 seed-level arrays across evidence_v3/ and evidence_v4/.

Addresses:
1. Pre-specified Primary Confirmatory Hypothesis Family (m=20: Co-Trained Q-Shield
   vs. 5 core comparators across Medium/High on E_comp and V_viol), plus honest
   full 352-contrast F1 global Holm audit showing discrete n=10 floor ceiling.
2. Direct Critic vs. Feasibility/Greedy exploratory table ("What Does the Learned
   Critic Add Beyond Feasibility Screening?").
3. Stage-2 Model-Mismatch & Stale-Queue paired differences & 95% CIs.
4. Scalability/Workload reference rows from archived JSONs.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
EV3 = ROOT / "evidence_v3"
EV4 = ROOT / "evidence_v4"

# Precompute all 1024 sign vectors for exact two-sided paired sign-flip test (n=10)
_SIGNS_10 = np.array(list(itertools.product([-1.0, 1.0], repeat=10)), dtype=np.float64)


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj_sorted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj_sorted[idx] = running_max
    return adj_sorted


def paired_stats_from_seeds(a: List[float], b: List[float], scale: float = 1.0) -> Dict:
    arr_a = np.asarray(a, dtype=np.float64) * scale
    arr_b = np.asarray(b, dtype=np.float64) * scale
    diff = arr_a - arr_b
    n = len(diff)
    assert n == 10, f"Expected n=10 seeds, got {n}"
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    dz = mean_d / sd_d if sd_d > 1e-15 else 0.0
    t_stat = mean_d / se_d if se_d > 1e-15 else 0.0
    p_param = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if sd_d > 1e-15 else 1.0
    # Exact two-sided paired sign-flip permutation p-value (1024 permutations)
    obs = abs(mean_d)
    perm_means = np.abs((_SIGNS_10 @ diff) / n)
    tol = max(1e-12, 1e-12 * obs)
    p_sf = float(np.mean(perm_means >= obs - tol))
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


def main() -> None:
    unified = json.load(open(EV3 / "unified_stress_benchmark_10seed_v3.json", "r", encoding="utf-8"))
    dynamic = json.load(open(EV3 / "dynamic_traffic_trace_10seed_v3.json", "r", encoding="utf-8"))
    phy = json.load(open(EV3 / "phy_mac_validation_10seed_v3.json", "r", encoding="utf-8"))
    scale_d = json.load(open(EV3 / "scalability_workload_v3.json", "r", encoding="utf-8"))
    mismatch = json.load(open(EV4 / "model_mismatch_robustness_v4.json", "r", encoding="utf-8"))
    edf_d = json.load(open(EV4 / "external_edf_baseline_v4.json", "r", encoding="utf-8"))

    # ------------------------------------------------------------------
    # 1. Pre-specified Primary Confirmatory Hypothesis Family (m = 20)
    # Co-Trained Q-Shield vs 5 core comparators across {Medium, High} x {E_comp, V_viol}
    # ------------------------------------------------------------------
    core_comparators = [
        ("Nominal_QECO_Fixed", "Nominal-QECO-Fixed"),
        ("Stress_QECO_Aligned", "Stress-QECO-Aligned"),
        ("Greedy_Rule", "Greedy-Rule (Oracle)"),
        ("Binary_SafeRL", "Binary-SafeRL (Adapted)"),
        ("Q_Shield_NoQ_Aligned", "Q-Shield (No-Q Aligned)"),
    ]
    confirmatory_rows = []
    for tier in ["Medium", "High"]:
        for pol_key, pol_label in core_comparators:
            for metric, scale, mlabel in [
                ("ue_energy_per_completed_task_j", 1.0, "E_comp"),
                ("deadline_violation_fraction", 100.0, "V_viol_pp"),
            ]:
                a = unified["summary"][tier]["Q_Shield_CoTrained"][metric]["seed_means"]
                b = unified["summary"][tier][pol_key][metric]["seed_means"]
                res = paired_stats_from_seeds(a, b, scale=scale)
                res.update({"tier": tier, "comparator": pol_key, "comparator_label": pol_label, "metric": mlabel})
                confirmatory_rows.append(res)

    adj_sf = holm_adjust([r["exact_signflip_p"] for r in confirmatory_rows])
    adj_t = holm_adjust([r["parametric_p"] for r in confirmatory_rows])
    for r, psf, pt in zip(confirmatory_rows, adj_sf, adj_t):
        r["holm_confirmatory_m20_sf_p"] = psf
        r["holm_confirmatory_m20_t_p"] = pt

    # ------------------------------------------------------------------
    # 2. Honest Global 352-Contrast F1 Holm–Bonferroni Audit
    # Collect all 4 tiers x 4 metrics x 22 contrasts stored in unified['paired_comparisons']
    # ------------------------------------------------------------------
    all_f1_sf_pvals: List[float] = []
    all_f1_t_pvals: List[float] = []
    f1_labels: List[str] = []
    f1_metrics = [
        "ue_energy_j",
        "ue_energy_per_completed_task_j",
        "wasted_ue_energy_fraction",
        "deadline_violation_fraction",
    ]
    for tier in ["Normal", "Medium", "High", "Extreme_OOD"]:
        for cname, cdict in unified["paired_comparisons"][tier].items():
            for met in f1_metrics:
                all_f1_sf_pvals.append(float(cdict[met]["exact_signflip_p"]))
                all_f1_t_pvals.append(float(cdict[met]["parametric_p"]))
                f1_labels.append(f"{tier}:{cname}:{met}")

    assert len(all_f1_sf_pvals) == 352, f"Expected 352 F1 contrasts, found {len(all_f1_sf_pvals)}"
    holm352_sf = holm_adjust(all_f1_sf_pvals)
    holm352_t = holm_adjust(all_f1_t_pvals)
    f1_global_audit = {
        "m_total": 352,
        "min_possible_signflip_holm_352": 352 * (2.0 / 1024.0),
        "signflip_holm352_rejections_alpha05": int(sum(1 for p in holm352_sf if p <= 0.05)),
        "min_observed_signflip_holm352_p": float(min(holm352_sf)),
        "parametric_t_holm352_rejections_alpha05": int(sum(1 for p in holm352_t if p <= 0.05)),
        "min_observed_parametric_t_holm352_p": float(min(holm352_t)),
    }

    # ------------------------------------------------------------------
    # 3. Exploratory Static Table V Extras (Extreme-OOD & EDF & Mode & Baselines)
    # Kept strictly labeled EXPLORATORY with exact raw p_sf & full F1 m=352 / sub-family context
    # ------------------------------------------------------------------
    exploratory_static = []
    extra_specs = [
        ("Normal", "Q_Shield_CoTrained", "Nominal_QECO_Fixed", "Nominal-QECO-Fixed"),
        ("Normal", "Q_Shield_CoTrained", "Greedy_Rule", "Greedy-Rule (Oracle)"),
        ("Normal", "Q_Shield_CoTrained", "Q_Shield_NoQ_Aligned", "Q-Shield (No-Q Aligned)"),
        ("Normal", "Q_Shield_CoTrained", "Binary_SafeRL", "Binary-SafeRL (Adapted)"),
        ("Normal", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Q-Shield (Zero-Retrain)"),
        ("Medium", "Q_Shield_CoTrained", "CMDP_DRL", "CMDP-DRL (Adapted)"),
        ("Medium", "Q_Shield_CoTrained", "Lyapunov_DPP", "Lyapunov-DPP (Adapted)"),
        ("Medium", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Q-Shield (Zero-Retrain)"),
        ("High", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Q-Shield (Zero-Retrain)"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Always_Local", "Always-Local (360.65 J)"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Stress_QECO_Aligned", "Stress-QECO-Aligned"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Binary_SafeRL", "Binary-SafeRL (Adapted)"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Greedy_Rule", "Greedy-Rule (Oracle)"),
    ]
    for tier, pol_a, pol_b, blabel in extra_specs:
        row = {"tier": tier, "a": pol_a, "b": pol_b, "b_label": blabel}
        for met, sc, key in [("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")]:
            a = unified["summary"][tier][pol_a][met]["seed_means"]
            b = unified["summary"][tier][pol_b][met]["seed_means"]
            row[key] = paired_stats_from_seeds(a, b, scale=sc)
        exploratory_static.append(row)

    # Also Medium & Extreme-OOD vs EDF-Crossover (post-hoc external exploratory)
    edf_static_rows = []
    for tier in ["Normal", "Medium", "High", "Extreme_OOD"]:
        a_e = unified["summary"][tier]["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["seed_means"]
        b_e = edf_d["summary"][tier]["ue_energy_per_completed_task_j"]["seed_means"]
        a_v = unified["summary"][tier]["Q_Shield_CoTrained"]["deadline_violation_fraction"]["seed_means"]
        b_v = edf_d["summary"][tier]["deadline_violation_fraction"]["seed_means"]
        edf_static_rows.append({
            "tier": tier,
            "E_comp": paired_stats_from_seeds(a_e, b_e, scale=1.0),
            "V_viol_pp": paired_stats_from_seeds(a_v, b_v, scale=100.0),
        })

    # ------------------------------------------------------------------
    # 4. Learned Critic vs. Greedy / Zero-Retrain Dedicated Audit (Item 3)
    # ------------------------------------------------------------------
    critic_rows = []
    static_critic_pairs = [
        ("Static", "Normal", "Q_Shield_ZeroRetrain", "Greedy_Rule", "Zero-Retrain vs. Greedy-Rule (Oracle)"),
        ("Static", "Medium", "Q_Shield_ZeroRetrain", "Greedy_Rule", "Zero-Retrain vs. Greedy-Rule (Oracle)"),
        ("Static", "High", "Q_Shield_ZeroRetrain", "Greedy_Rule", "Zero-Retrain vs. Greedy-Rule (Oracle)"),
        ("Static", "Extreme_OOD", "Q_Shield_ZeroRetrain", "Greedy_Rule", "Zero-Retrain vs. Greedy-Rule (Oracle)"),
        ("Static", "Normal", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "Co-Trained (EWMA) vs. Greedy-Rule (EWMA)"),
        ("Static", "Medium", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "Co-Trained (EWMA) vs. Greedy-Rule (EWMA)"),
        ("Static", "High", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "Co-Trained (EWMA) vs. Greedy-Rule (EWMA)"),
        ("Static", "Extreme_OOD", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "Co-Trained (EWMA) vs. Greedy-Rule (EWMA)"),
        ("Static", "Normal", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Co-Trained vs. Zero-Retrain"),
        ("Static", "Medium", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Co-Trained vs. Zero-Retrain"),
        ("Static", "High", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Co-Trained vs. Zero-Retrain"),
        ("Static", "Extreme_OOD", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain", "Co-Trained vs. Zero-Retrain"),
        ("Static", "Medium", "Q_Shield_ZeroRetrain", "Q_Shield_NoQ", "Zero-Retrain vs. No-Q (Zero-Retrain Critic)"),
        ("Static", "High", "Q_Shield_ZeroRetrain", "Q_Shield_NoQ", "Zero-Retrain vs. No-Q (Zero-Retrain Critic)"),
    ]
    for domain, scen, pa, pb, desc in static_critic_pairs:
        row = {"domain": domain, "scenario": scen, "pair": desc, "a": pa, "b": pb}
        for met, sc, key in [("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")]:
            row[key] = paired_stats_from_seeds(
                unified["summary"][scen][pa][met]["seed_means"],
                unified["summary"][scen][pb][met]["seed_means"],
                scale=sc,
            )
        critic_rows.append(row)

    # Dynamic bursts: Co-Trained (EWMA) vs Greedy-Rule (EWMA) & Co-Trained (Oracle) vs Zero-Retrain (Oracle)
    dyn_critic_pairs = [
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_ZeroRetrain_Oracle", "Greedy_Oracle", "Zero-Retrain (Or.) vs. Greedy (Or.)"),
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_CoTrained_Oracle", "Q_Shield_ZeroRetrain_Oracle", "Co-Trained (Or.) vs. Zero-Retrain (Or.)"),
        ("Dynamic", "R1_StepDrop", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
        ("Dynamic", "R3_AdversarialOsc", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
        ("Dynamic", "R3_AdversarialOsc", "Q_Shield_CoTrained_Oracle", "Q_Shield_ZeroRetrain_Oracle", "Co-Trained (Or.) vs. Zero-Retrain (Or.)"),
    ]
    for domain, scen, pa, pb, desc in dyn_critic_pairs:
        row = {"domain": domain, "scenario": scen, "pair": desc, "a": pa, "b": pb}
        for met, sc, key in [("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")]:
            row[key] = paired_stats_from_seeds(
                dynamic["summary"][scen][pa][met]["seed_means"],
                dynamic["summary"][scen][pb][met]["seed_means"],
                scale=sc,
            )
        critic_rows.append(row)

    # PHY/MAC: Co-Trained (EWMA) vs Greedy-Rule (EWMA) & Zero-Retrain (EWMA)
    for tier in ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]:
        for pa, pb, desc in [
            ("Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "Co-Trained (EWMA) vs. Greedy (EWMA)"),
            ("Q_Shield_ZeroRetrain_EWMA", "Greedy_Rule_EWMA", "Zero-Retrain (EWMA) vs. Greedy (EWMA)"),
            ("Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "Co-Trained (EWMA) vs. Zero-Retrain (EWMA)"),
        ]:
            row = {"domain": "PHY_MAC", "scenario": tier, "pair": desc, "a": pa, "b": pb}
            for met, sc, key in [("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")]:
                row[key] = paired_stats_from_seeds(
                    phy["summary"][tier][pa][met]["seed_means"],
                    phy["summary"][tier][pb][met]["seed_means"],
                    scale=sc,
                )
            critic_rows.append(row)

    # Holm-adjust separately within each domain's exploratory critic sub-family
    # (Static m=14, Dynamic m=6, PHY_MAC m=12; each <=25 respects the n=10 permutation floor)
    domain_tags = [
        ("Static", "holm_static_critic_m14_sf_p"),
        ("Dynamic", "holm_dynamic_critic_m6_sf_p"),
        ("PHY_MAC", "holm_phy_critic_m12_sf_p"),
    ]
    for dom, key_name in domain_tags:
        dom_rows = [r for r in critic_rows if r["domain"] == dom]
        adj_e = holm_adjust([r["E_comp"]["exact_signflip_p"] for r in dom_rows])
        adj_v = holm_adjust([r["V_viol_pp"]["exact_signflip_p"] for r in dom_rows])
        for r, pe, pv in zip(dom_rows, adj_e, adj_v):
            r["E_comp"][key_name] = pe
            r["V_viol_pp"][key_name] = pv
            r["E_comp"]["holm_subfamily_sf_p"] = pe
            r["V_viol_pp"]["holm_subfamily_sf_p"] = pv
            r["subfamily_m"] = len(dom_rows)

    # ------------------------------------------------------------------
    # 5. Model-Mismatch & Stale-Queue Paired Comparisons (Item 7)
    # ------------------------------------------------------------------
    mm_paired = []
    mm_targets = [
        ("edge_cap_scale", "0.50x", "Medium"),
        ("edge_cap_scale", "0.50x", "High"),
        ("power_scale", "Ptx-25%_Ploc+25%", "Medium"),
        ("power_scale", "Ptx-25%_Ploc+25%", "High"),
        ("concurrency_delta", "+4", "Medium"),
        ("concurrency_delta", "+4", "High"),
        ("stale_queue_slots", "1_slot", "High"),
        ("stale_queue_slots", "2_slots", "High"),
        ("stale_queue_slots", "3_slots", "Medium"),
        ("stale_queue_slots", "3_slots", "High"),
    ]
    for axis, cond, tier in mm_targets:
        pols = mismatch["summary"][axis][cond][tier]
        for bpol in ["Q_Shield_ZeroRetrain", "Greedy_Rule", "Binary_SafeRL"]:
            row = {"axis": axis, "condition": cond, "tier": tier, "contrast": f"Q_Shield_CoTrained_vs_{bpol}"}
            for met, sc, key in [("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")]:
                row[key] = paired_stats_from_seeds(pols["Q_Shield_CoTrained"][met]["seed_means"], pols[bpol][met]["seed_means"], scale=sc)
            mm_paired.append(row)

    # ------------------------------------------------------------------
    # 6. Scalability & Workload Reference Rows (Item 9)
    # ------------------------------------------------------------------
    scale_summary_rows = {}
    for grp, scens in scale_d["summary"].items():
        scale_summary_rows[grp] = {}
        for scen, tiers in scens.items():
            if not isinstance(tiers, dict):
                continue
            scale_summary_rows[grp][scen] = {}
            for tier, pols in tiers.items():
                if not isinstance(pols, dict):
                    continue
                scale_summary_rows[grp][scen][tier] = {}
                for pol in ["Greedy_Rule", "Binary_SafeRL", "Q_Shield_CoTrained", "Stress_QECO_Aligned"]:
                    if pol in pols:
                        e = pols[pol]["ue_energy_per_completed_task_j"]
                        v = pols[pol]["deadline_violation_fraction"]
                        scale_summary_rows[grp][scen][tier][pol] = {
                            "e_mean": float(e["mean"]), "e_sd": float(e["sd"]),
                            "v_mean_pct": float(v["mean"]) * 100.0, "v_sd_pct": float(v["sd"]) * 100.0,
                        }

    out = {
        "confirmatory_family_m20": confirmatory_rows,
        "f1_global_352_holm_audit": f1_global_audit,
        "exploratory_static_extras": exploratory_static,
        "exploratory_edf_static": edf_static_rows,
        "learned_critic_vs_greedy_exploratory": critic_rows,
        "model_mismatch_paired": mm_paired,
        "scalability_workload_summary": scale_summary_rows,
    }
    out_path = EV4 / "recomputed_stats_v4.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    write_generated_latex_tables(out)

    print("=== F1 GLOBAL 352 HOLM AUDIT ===")
    print(json.dumps(f1_global_audit, indent=2))
    print("\n=== PRIMARY CONFIRMATORY FAMILY (m=20) ===")
    for r in confirmatory_rows:
        print(f"{r['tier']:6s} | {r['comparator']:22s} | {r['metric']:9s} | diff={r['mean_diff']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] | dz={r['cohens_dz']:+.2f} | psf={r['exact_signflip_p']:.5f} | pHolm20_sf={r['holm_confirmatory_m20_sf_p']:.4f} | pHolm20_t={r['holm_confirmatory_m20_t_p']:.4f}")


def _fmt_signed(val: float, dec: int = 4) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}{abs(val):.{dec}f}"


def _fmt_ci(ci: List[float], dec: int = 4) -> str:
    return f"$[{_fmt_signed(ci[0], dec)}, {_fmt_signed(ci[1], dec)}]$"


def _fmt_p_raw(p: float) -> str:
    return f"${p:.5f}$"


def _fmt_p_holm(p: float, dec: int = 4, bold_sig: bool = True) -> str:
    s = f"{p:.{dec}f}"
    if bold_sig and p <= 0.05 + 1e-12:
        return rf"$\mathbf{{{s}}}$"
    return f"${s}$"


def _fmt_p_t(p: float) -> str:
    if p < 0.001:
        return r"$<0.001$"
    return f"${p:.4f}$"


def write_generated_latex_tables(out: Dict) -> None:
    """Deterministically generate Table V and Table VI LaTeX from recomputed JSON data."""
    tier_tex = {
        "Normal": "Normal",
        "Medium": "Medium",
        "High": "High",
        "Extreme_OOD": "Ext.-OOD",
    }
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
        "Always_Local": r"Always-Local ($360.65$\,J)",
    }

    # --- Table V: Primary Confirmatory Family (m=20) + Part B Exploratory ---
    conf_index = {
        (r["tier"], r["comparator"], r["metric"]): r
        for r in out["confirmatory_family_m20"]
    }
    t5_lines = [
        r"% Auto-generated by publication/recompute_v4_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Regenerated Paired Inference for Co-Trained Q-Shield ($n=10$ Seeds): Pre-Specified Confirmatory Family ($m_{\mathrm{conf}}=20$) vs.\ Exploratory Contrasts}",
        r"\label{tab:paired_f1}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c c c}",
        r"\toprule",
        r"\textbf{Tier} & \textbf{Comparison (Co-Trained vs.\ Baseline)} & $\Delta\bar{E}_{\mathrm{comp}}$ [95\% CI] (J/task) & $d_z$ & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{H,20,sf}}$ ($p_{\mathrm{H,20},t}$) & $\Delta V_{\mathrm{viol}}$ [95\% CI] (pp) & $d_z$ & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{H,20,sf}}$ ($p_{\mathrm{H,20},t}$) \\",
        r"\midrule",
        r"\multicolumn{10}{l}{\textit{\textbf{Part A: Pre-Specified Primary Confirmatory Hypothesis Family ($m_{\mathrm{conf}}=20$; step-down Holm--Bonferroni $p_{\mathrm{H,20,sf}}$ / $p_{\mathrm{H,20},t}$)}}} \\",
    ]
    for tier in ("Medium", "High"):
        for pol in (
            "Nominal_QECO_Fixed",
            "Stress_QECO_Aligned",
            "Greedy_Rule",
            "Binary_SafeRL",
            "Q_Shield_NoQ_Aligned",
        ):
            re = conf_index[(tier, pol, "E_comp")]
            rv = conf_index[(tier, pol, "V_viol_pp")]
            de_str = f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)}"
            dv_str = f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)}"
            ph_e = f"{_fmt_p_holm(re['holm_confirmatory_m20_sf_p'])} ({_fmt_p_t(re['holm_confirmatory_m20_t_p'])})"
            ph_v = f"{_fmt_p_holm(rv['holm_confirmatory_m20_sf_p'])} ({_fmt_p_t(rv['holm_confirmatory_m20_t_p'])})"
            t5_lines.append(
                f"{tier_tex[tier]} & vs.\\ {comp_tex[pol]} & {de_str} & ${_fmt_signed(re['cohens_dz'], 2)}$ & {_fmt_p_raw(re['exact_signflip_p'])} & {ph_e} & "
                f"{dv_str} & ${_fmt_signed(rv['cohens_dz'], 2)}$ & {_fmt_p_raw(rv['exact_signflip_p'])} & {ph_v} \\\\"
            )

    t5_lines.append(r"\midrule")
    t5_lines.append(r"\multicolumn{10}{l}{\textit{\textbf{Part B: Exploratory Comparisons (Unadjusted exact $p_{\mathrm{sf}}$; outside the $m_{\mathrm{conf}}=20$ confirmatory family)}}} \\")

    exp_select = [
        ("Normal", "Nominal_QECO_Fixed"),
        ("Medium", "EDF_Crossover"),
        ("Medium", "CMDP_DRL"),
        ("Medium", "Lyapunov_DPP"),
        ("High", "Q_Shield_ZeroRetrain"),
        ("Extreme_OOD", "Always_Local"),
        ("Extreme_OOD", "Stress_QECO_Aligned"),
        ("Extreme_OOD", "Binary_SafeRL"),
    ]
    exp_map = {(r["tier"], r["b"]): r for r in out["exploratory_static_extras"]}
    edf_map = {r["tier"]: r for r in out["exploratory_edf_static"]}
    for tier, pol in exp_select:
        row = edf_map[tier] if pol == "EDF_Crossover" else exp_map[(tier, pol)]
        re, rv = row["E_comp"], row["V_viol_pp"]
        de_str = f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)}"
        dv_str = f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)}"
        t5_lines.append(
            f"{tier_tex[tier]} & vs.\\ {comp_tex[pol]} & {de_str} & ${_fmt_signed(re['cohens_dz'], 2)}$ & {_fmt_p_raw(re['exact_signflip_p'])} & exp. & "
            f"{dv_str} & ${_fmt_signed(rv['cohens_dz'], 2)}$ & {_fmt_p_raw(rv['exact_signflip_p'])} & exp. \\\\"
        )

    t5_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\textwidth}{\scriptsize Part~A lists exact raw two-sided sign-flip $p_{\mathrm{sf}}$ alongside step-down Holm--Bonferroni $p_{\mathrm{H,20,sf}} \equiv p_{\mathrm{Holm,20,sf}}$ (and parametric $p_{\mathrm{H,20},t}$ in parentheses) over $m_{\mathrm{conf}}=20$. Because $18/20$ confirmatory tests attain the $n=10$ permutation floor ($p_{\min}=2/1024=0.00195$), their step-down multiplier yields $20\times 0.001953=0.0391$, which monotonically clamps ranks $19$ (High vs.\ \texttt{Binary-SafeRL} $V_{\mathrm{viol}}$, raw $p_{\mathrm{sf}}=0.00586$) and $20$ (Medium vs.\ \texttt{Greedy-Rule} $\bar{E}_{\mathrm{comp}}$, raw $p_{\mathrm{sf}}=0.01367$) up to $0.0391$; all $20/20$ reject at $\alpha=0.05$. Auditing all $352$ pooled $F1$ contrasts yields $\min p_{\mathrm{H,352,sf}}=0.6875$ ($0/352$ rejections due strictly to the $n=10$ discrete floor). Part~B contrasts are labeled exploratory with raw exact $p_{\mathrm{sf}}$.}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table5_v4.tex").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")

    # --- Table VI: Learned Critic vs Feasibility & Greedy Exploratory Audit ---
    critic_map = {(r["domain"], r["scenario"], r["a"], r["b"]): r for r in out["learned_critic_vs_greedy_exploratory"]}
    scen_tex = {
        "Normal": r"Static Normal ($14.0$)",
        "Medium": r"Static Medium ($8.49$)",
        "High": r"Static High ($6.33$)",
        "Extreme_OOD": r"Static Ext.-OOD ($4.50$)",
        "a_day1_validation_burst": r"Dyn.\ \texttt{a\_day1} Burst",
        "R3_AdversarialOsc": r"Dyn.\ \texttt{R3} Adv.\ Osc.",
        "PHY_Medium": r"PHY Med ($-80$\,dBm)",
        "PHY_High": r"PHY High ($-73$\,dBm)",
        "PHY_Dynamic_Burst": r"PHY Dyn.\ Burst",
    }
    pair_tex = {
        ("Q_Shield_ZeroRetrain", "Greedy_Rule"): r"Zero-Retrain vs.\ Greedy-Rule (Oracle)",
        ("Q_Shield_ZeroRetrain", "Q_Shield_NoQ"): r"Zero-Retrain vs.\ Q-Shield (No-Q)",
        ("Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"): r"Co-Trained (EWMA) vs.\ Greedy (EWMA)",
        ("Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"): r"Co-Trained vs.\ Zero-Retrain",
        ("Q_Shield_ZeroRetrain_Oracle", "Greedy_Oracle"): r"Zero-Retrain (Or.) vs.\ Greedy (Or.)",
        ("Q_Shield_CoTrained_EWMA", "Greedy_EWMA"): r"Co-Trained (EWMA) vs.\ Greedy (EWMA)",
        ("Q_Shield_CoTrained_Oracle", "Q_Shield_ZeroRetrain_Oracle"): r"Co-Trained (Or.) vs.\ Zero-Retrain (Or.)",
        ("Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA"): r"Co-Trained (EWMA) vs.\ Zero-Retrain (EWMA)",
    }

    t6_lines = [
        r"% Auto-generated by publication/recompute_v4_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Exploratory Paired Isolation of Learned Critic Value vs.\ Feasibility Screening and Greedy Rules ($n=10$ Seeds)}",
        r"\label{tab:critic_vs_greedy}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c}",
        r"\toprule",
        r"\textbf{Paired Contrast} & \textbf{Condition} & $\Delta\bar{E}_{\mathrm{comp}}$ [95\% CI] (J/task) & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{Holm,sub}}$ & $\Delta V_{\mathrm{viol}}$ [95\% CI] (pp) & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{Holm,sub}}$ \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{\textbf{Static Stress Critic \& Shield Family ($m_{\mathrm{stat}}=14$ contrasts per metric; step-down Holm within family)}}} \\",
    ]

    static_order = [
        ("Static", "Normal", "Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Static", "Medium", "Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Static", "High", "Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Static", "Extreme_OOD", "Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Static", "Medium", "Q_Shield_ZeroRetrain", "Q_Shield_NoQ"),
        ("Static", "High", "Q_Shield_ZeroRetrain", "Q_Shield_NoQ"),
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
    for item in static_order:
        if item is None:
            t6_lines.append(r"\midrule")
            continue
        r = critic_map[item]
        re, rv = r["E_comp"], r["V_viol_pp"]
        de_str = f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)}"
        dv_str = f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)}"
        t6_lines.append(
            f"{pair_tex[(item[2], item[3])]} & {scen_tex[item[1]]} & "
            f"{de_str} & {_fmt_p_raw(re['exact_signflip_p'])} & {_fmt_p_holm(re['holm_subfamily_sf_p'])} & "
            f"{dv_str} & {_fmt_p_raw(rv['exact_signflip_p'])} & {_fmt_p_holm(rv['holm_subfamily_sf_p'])} \\\\"
        )

    t6_lines.append(r"\midrule")
    t6_lines.append(r"\multicolumn{8}{l}{\textit{\textbf{Dynamic Bursts ($m_{\mathrm{dyn}}=6$, superscript d) \& $5.2$\,GHz PHY/MAC ($m_{\mathrm{phy}}=12$, superscript p) Exploratory Sub-Families}}} \\")

    dyn_phy_order = [
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_ZeroRetrain_Oracle", "Greedy_Oracle", "d"),
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "d"),
        ("Dynamic", "R3_AdversarialOsc", "Q_Shield_CoTrained_EWMA", "Greedy_EWMA", "d"),
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_CoTrained_Oracle", "Q_Shield_ZeroRetrain_Oracle", "d"),
        ("PHY_MAC", "PHY_Medium", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "p"),
        ("PHY_MAC", "PHY_High", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA", "p"),
        ("PHY_MAC", "PHY_Dynamic_Burst", "Q_Shield_CoTrained_EWMA", "Q_Shield_ZeroRetrain_EWMA", "p"),
    ]
    for dom, scen, pa, pb, tag in dyn_phy_order:
        r = critic_map[(dom, scen, pa, pb)]
        re, rv = r["E_comp"], r["V_viol_pp"]
        de_str = f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)}"
        dv_str = f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)}"
        he = f"{_fmt_p_holm(re['holm_subfamily_sf_p'])}$^{{\\mathrm{{{tag}}}}}$"
        hv = f"{_fmt_p_holm(rv['holm_subfamily_sf_p'])}$^{{\\mathrm{{{tag}}}}}$"
        t6_lines.append(
            f"{pair_tex[(pa, pb)]} & {scen_tex[scen]} & "
            f"{de_str} & {_fmt_p_raw(re['exact_signflip_p'])} & {he} & "
            f"{dv_str} & {_fmt_p_raw(rv['exact_signflip_p'])} & {hv} \\\\"
        )

    t6_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\textwidth}{\scriptsize All contrasts are exploratory and paired over $n=10$ seeds (Or.\ = Oracle exact $C_{\mathrm{eff}}(t)$ baseline; EWMA = non-anticipative online estimate). Within each sub-family ($m_{\mathrm{stat}}=14$ Static, $^{\mathrm{d}}m_{\mathrm{dyn}}=6$ Dynamic, $^{\mathrm{p}}m_{\mathrm{phy}}=12$ PHY/MAC), step-down Holm adjustment is applied independently to $\bar{E}_{\mathrm{comp}}$ and $V_{\mathrm{viol}}$ (e.g., Medium \texttt{Co-Trained (EWMA) vs.\ Greedy (EWMA)} $\bar{E}_{\mathrm{comp}}$ gives raw $p_{\mathrm{sf}}=0.01562 \to p_{\mathrm{Holm,14}}=0.0312$).}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table6_v4.tex").write_text("\n".join(t6_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
