"""Generate unified v3 publication tables (CSV/MD/LaTeX) and 300-DPI IEEE vector figures (PDF/PNG).

Reads exclusively from `publication/evidence_v3/` and writes exclusively to
`publication/tables_v3/` and `publication/figures_v3/` (never touches v2 artifacts).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EVID = ROOT / "publication" / "evidence_v3"
TAB_DIR = ROOT / "publication" / "tables_v3"
FIG_DIR = ROOT / "publication" / "figures_v3"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

POLICY_LABELS = {
    "Original_QECO": "Original QECO (Frozen)",
    "Nominal_QECO_Fixed": "Nominal-QECO-Fixed",
    "Always_Local": "Always-Local",
    "Fixed_Edge_0": "Fixed-Edge-0",
    "Greedy_Rule": "Greedy-Rule (Oracle)",
    "Greedy_Rule_EWMA": "Greedy-Rule (EWMA)",
    "Old_Selector": "Baseline Selector",
    "Stress_QECO": "Stress-QECO (Legacy R.)",
    "Stress_QECO_EWMA": "Stress-QECO (EWMA)",
    "Stress_QECO_Aligned": "Stress-QECO-Aligned",
    "Stress_QECO_Aligned_EWMA": "Stress-QECO-Aligned (EWMA)",
    "CMDP_DRL": "CMDP-DRL",
    "Lyapunov_DPP": "Lyapunov-DPP",
    "Binary_SafeRL": "Binary-SafeRL",
    "Q_Shield_NoQ": "Q-Shield (No-Q)",
    "Q_Shield_NoQ_Aligned": "Q-Shield (No-Q Aligned)",
    "Q_Shield_NaiveStack": "Q-Shield (Naive Stack)",
    "Q_Shield_ZeroRetrain": "Q-Shield (Zero-Retrain)",
    "Q_Shield_ZeroRetrain_EWMA": "Q-Shield (Zero-Retrain EWMA)",
    "Q_Shield_CoTrained": "Q-Shield (Co-Trained)",
    "Q_Shield_CoTrained_EWMA": "Q-Shield (Co-Trained EWMA)",
}


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(row[c]) else str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def _tex_escape(s: str) -> str:
    for ch, rep in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_")):
        s = s.replace(ch, rep)
    return s


def df_to_latex(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    spec = " ".join("l" if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c]) else "r" for c in cols)
    lines = [
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(_tex_escape(str(c)) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        cells = ["---" if pd.isna(row[c]) else _tex_escape(str(row[c])) for c in cols]
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def save_table(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(TAB_DIR / f"{stem}.csv", index=False)
    (TAB_DIR / f"{stem}.md").write_text(df_to_markdown(df), encoding="utf-8")
    (TAB_DIR / f"{stem}.tex").write_text(df_to_latex(df), encoding="utf-8")


def _fmt(mean: float, sd: float, dec: int = 2, scale: float = 1.0) -> str:
    return f"{mean * scale:.{dec}f} ± {sd * scale:.{dec}f}"


def build_all_tables(ev: dict) -> str:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    summary_lines = ["# Q-Shield v3 Verified Evidence Summary (Generated from evidence_v3/)\n"]

    # 1. Static Stress Benchmark (21 policies x 4 tiers)
    stress = ev["stress"]
    s_rows = []
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        summary_lines.append(f"\n## Static Stress: {st}")
        for pol in stress["policies"]:
            d = stress["summary"][st][pol]
            lbl = POLICY_LABELS.get(pol, pol)
            s_rows.append({
                "Stress": st.replace("_", " "),
                "Policy": lbl,
                "UE_J_Mean": round(d["ue_energy_j"]["mean"], 2),
                "UE_J_SD": round(d["ue_energy_j"]["sd"], 2),
                "Sys_J_Mean": round(d["system_energy_j"]["mean"], 2),
                "TX_J_Mean": round(d["tx_energy_j"]["mean"], 2),
                "J_Comp_Mean": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                "J_Comp_SD": round(d["ue_energy_per_completed_task_j"]["sd"], 4),
                "Waste_Pct_Mean": round(100.0 * d["wasted_ue_energy_fraction"]["mean"], 2),
                "Waste_Pct_SD": round(100.0 * d["wasted_ue_energy_fraction"]["sd"], 2),
                "Viol_Pct_Mean": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                "Viol_Pct_SD": round(100.0 * d["deadline_violation_fraction"]["sd"], 2),
                "Goodput_Pct": round(100.0 * d["goodput_fraction"]["mean"], 2),
                "Offl_Pct": round(100.0 * d["offloaded_fraction"]["mean"], 2),
            })
            summary_lines.append(
                f"- {lbl}: UE={_fmt(d['ue_energy_j']['mean'], d['ue_energy_j']['sd'], 2)}, "
                f"Sys={d['system_energy_j']['mean']:.2f}, TX={d['tx_energy_j']['mean']:.2f}, "
                f"J/c={_fmt(d['ue_energy_per_completed_task_j']['mean'], d['ue_energy_per_completed_task_j']['sd'], 4)}, "
                f"Waste={_fmt(d['wasted_ue_energy_fraction']['mean'], d['wasted_ue_energy_fraction']['sd'], 2, 100.0)}%, "
                f"Viol={_fmt(d['deadline_violation_fraction']['mean'], d['deadline_violation_fraction']['sd'], 2, 100.0)}%, "
                f"Offl={100.0 * d['offloaded_fraction']['mean']:.2f}%"
            )
    save_table(pd.DataFrame(s_rows), "table_unified_stress_10seed_v3")

    # 2. Paired Significance (F1_Static_Primary)
    p_rows = []
    summary_lines.append("\n## F1 Paired Comparisons (Static Stress)")
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        for comp_key, comp_data in stress["paired_comparisons"][st].items():
            for m_key, m_lbl, scale, dec in (
                ("ue_energy_j", "UE Energy (J)", 1.0, 2),
                ("ue_energy_per_completed_task_j", "J/Completed", 1.0, 4),
                ("wasted_ue_energy_fraction", "Wasted (%)", 100.0, 2),
                ("deadline_violation_fraction", "Violations (pp)", 100.0, 2),
            ):
                s = comp_data[m_key]
                p_rows.append({
                    "Stress": st.replace("_", " "),
                    "Comparison": comp_key,
                    "Metric": m_lbl,
                    "Mean_Diff": round(s["mean"] * scale, dec),
                    "CI95_Low": round(s["ci95"][0] * scale, dec),
                    "CI95_High": round(s["ci95"][1] * scale, dec),
                    "Cohens_dz": round(s["cohens_dz"], 3) if s["cohens_dz"] is not None else None,
                    "t_stat": round(s["t_stat"], 2) if s["t_stat"] is not None else None,
                    "p_signflip": round(s["exact_signflip_p"], 5),
                    "p_t": f"{s['parametric_p']:.3e}" if s["parametric_p"] is not None else None,
                    "p_wilcoxon": round(s["wilcoxon_p"], 5) if s["wilcoxon_p"] is not None else None,
                    "p_holm_sf": round(s["p_holm_signflip"], 5),
                    "q_bh_sf": round(s["q_bh_signflip"], 5),
                    "p_holm_t": f"{s['p_holm_t']:.3e}",
                    "q_bh_global_sf": round(s["q_bh_global_signflip"], 5),
                })
            s_jc = comp_data["ue_energy_per_completed_task_j"]
            s_vl = comp_data["deadline_violation_fraction"]
            summary_lines.append(
                f"- [{st}] {comp_key}: dJ/c={s_jc['mean']:+.4f} [{s_jc['ci95'][0]:+.4f},{s_jc['ci95'][1]:+.4f}] "
                f"(dz={s_jc['cohens_dz']:.2f}, t={s_jc['t_stat']:.1f}, p_sf={s_jc['exact_signflip_p']:.5f}, "
                f"p_holm_sf={s_jc['p_holm_signflip']:.5f}, p_holm_t={s_jc['p_holm_t']:.2e}) | "
                f"dViol={100*s_vl['mean']:+.2f}pp [{100*s_vl['ci95'][0]:+.2f},{100*s_vl['ci95'][1]:+.2f}] "
                f"(dz={s_vl['cohens_dz']:.2f}, t={s_vl['t_stat']:.1f}, p_sf={s_vl['exact_signflip_p']:.5f}, "
                f"p_holm_sf={s_vl['p_holm_signflip']:.5f}, p_holm_t={s_vl['p_holm_t']:.2e})"
            )
    save_table(pd.DataFrame(p_rows), "table_paired_significance_10seed_v3")

    # 3. Matched-Task Counterfactuals
    cf_rows = []
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        for pol, c in stress["counterfactuals"][st].items():
            cf_rows.append({
                "Stress": st.replace("_", " "),
                "Policy": POLICY_LABELS.get(pol, pol),
                "Offloaded_Tasks": c["total_offloaded_tasks"],
                "Local_Full_J": round(c["local_full_work_energy_j"]["mean"], 4),
                "Offl_Full_J": round(c["offload_full_work_energy_j"]["mean"], 4),
                "Offl_Obs_J": round(c["offload_actual_energy_j"]["mean"], 4),
                "Full_Sav_Pct": round(100.0 * c["matched_full_work_saving_fraction"]["mean"], 2),
                "Obs_Sav_Pct": round(100.0 * c["matched_observed_saving_fraction"]["mean"], 2),
                "Loc_Feas_Pct": round(100.0 * c["local_feasible_fraction"]["mean"], 2),
                "Offl_Succ_Pct": round(100.0 * c["offload_success_fraction"]["mean"], 2),
            })
    save_table(pd.DataFrame(cf_rows), "table_matched_counterfactual_10seed_v3")

    # 4. Dynamic Traces (15 policies x 4 scenarios)
    dyn = ev["dyn"]
    d_rows = []
    summary_lines.append("\n## Dynamic Traces & Robustness (4 Scenarios x 15 Policies)")
    for sc, sc_data in dyn["summary"].items():
        summary_lines.append(f"\n### {sc}")
        for pol, d in sc_data.items():
            if pol in ("trace_stats", "ewma_tracking_trajectory"):
                continue
            d_rows.append({
                "Scenario": sc,
                "Policy": pol,
                "UE_J_Mean": round(d["ue_energy_j"]["mean"], 2),
                "UE_J_SD": round(d["ue_energy_j"]["sd"], 2),
                "J_Comp_Mean": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                "J_Comp_SD": round(d["ue_energy_per_completed_task_j"]["sd"], 4),
                "Waste_Pct_Mean": round(100.0 * d["wasted_ue_energy_fraction"]["mean"], 2),
                "Viol_Pct_Mean": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                "Viol_Pct_SD": round(100.0 * d["deadline_violation_fraction"]["sd"], 2),
                "Offl_Pct_Mean": round(100.0 * d["offloaded_fraction"]["mean"], 2),
                "Cap_MAE_Mean": round(d["capacity_mae"]["mean"], 3) if "capacity_mae" in d else None,
                "Cap_MAE_SD": round(d["capacity_mae"]["sd"], 3) if "capacity_mae" in d else None,
            })
            mae_s = f", MAE={d['capacity_mae']['mean']:.2f}±{d['capacity_mae']['sd']:.2f}" if "capacity_mae" in d else ""
            summary_lines.append(
                f"- {pol}: UE={d['ue_energy_j']['mean']:.2f}±{d['ue_energy_j']['sd']:.2f}, "
                f"J/c={d['ue_energy_per_completed_task_j']['mean']:.4f}±{d['ue_energy_per_completed_task_j']['sd']:.4f}, "
                f"Viol={100*d['deadline_violation_fraction']['mean']:.2f}±{100*d['deadline_violation_fraction']['sd']:.2f}%{mae_s}"
            )
    save_table(pd.DataFrame(d_rows), "table_dynamic_traces_10seed_v3")

    # 5. Reconciled Ablation Ladder
    asr = ev["asr"]
    abl = asr["ablation_ladder"]
    a_rows = []
    summary_lines.append("\n## 8-Stage Reconciled Ablation Ladder")
    for st in ("Normal", "Medium", "High", "Extreme_OOD"):
        for sn in abl["stage_order"]:
            d = abl["summary"][st][sn]
            a_rows.append({
                "Stress": st,
                "Stage": sn,
                "UE_J_Mean": round(d["ue_energy_j"]["mean"], 2),
                "UE_J_SD": round(d["ue_energy_j"]["sd"], 2),
                "J_Comp_Mean": round(d["j_per_completed"]["mean"], 4),
                "J_Comp_SD": round(d["j_per_completed"]["sd"], 4),
                "Viol_Pct_Mean": round(100.0 * d["violation_rate"]["mean"], 2),
                "Viol_Pct_SD": round(100.0 * d["violation_rate"]["sd"], 2),
                "Waste_Pct_Mean": round(100.0 * d["wasted_energy_frac"]["mean"], 2),
                "Waste_Pct_SD": round(100.0 * d["wasted_energy_frac"]["sd"], 2),
            })
            if st in ("Medium", "High"):
                summary_lines.append(
                    f"- [{st}] {sn}: J/c={d['j_per_completed']['mean']:.4f}±{d['j_per_completed']['sd']:.4f}, "
                    f"Viol={100*d['violation_rate']['mean']:.2f}±{100*d['violation_rate']['sd']:.2f}%, "
                    f"Waste={100*d['wasted_energy_frac']['mean']:.2f}%"
                )
        for dk, dv in abl["incremental_deltas"][st].items():
            if st in ("Medium", "High"):
                jc = dv["j_per_completed"]
                vl = dv["violation_rate"]
                summary_lines.append(
                    f"  * Delta [{st}] {dk}: dJ/c={jc['mean']:+.4f} (dz={jc['cohens_dz']:.2f}, p_sf={jc['exact_signflip_p']:.4f}, p_holm={jc['p_holm_signflip']:.4f}), "
                    f"dViol={100*vl['mean']:+.2f}pp (dz={vl['cohens_dz']:.2f}, p_sf={vl['exact_signflip_p']:.4f})"
                )
    save_table(pd.DataFrame(a_rows), "table_ablation_ladder_10seed_v3")

    # 6. Sensitivity & R2 Noise & EWMA Sweeps
    sn_rows = []
    for sw_name, sw_map in asr["hyperparameter_sensitivity"].items():
        for st, items in sw_map.items():
            for it in items:
                sn_rows.append({
                    "Sweep": sw_name,
                    "Stress": st,
                    "Param": it["param"],
                    "J_Comp_Mean": round(it["j_per_completed"]["mean"], 4),
                    "J_Comp_SD": round(it["j_per_completed"]["sd"], 4),
                    "Viol_Pct_Mean": round(100.0 * it["violation_rate"]["mean"], 2),
                    "Viol_Pct_SD": round(100.0 * it["violation_rate"]["sd"], 2),
                    "Waste_Pct_Mean": round(100.0 * it["wasted_energy_frac"]["mean"], 2),
                })
    for st, pol_map in asr["robustness_sweeps"]["R2_NoisyCap"].items():
        for pol, items in pol_map.items():
            for it in items:
                sn_rows.append({
                    "Sweep": f"R2_NoisyCap_{pol}",
                    "Stress": st,
                    "Param": it["sigma"],
                    "J_Comp_Mean": round(it["j_per_completed"]["mean"], 4),
                    "J_Comp_SD": round(it["j_per_completed"]["sd"], 4),
                    "Viol_Pct_Mean": round(100.0 * it["violation_rate"]["mean"], 2),
                    "Viol_Pct_SD": round(100.0 * it["violation_rate"]["sd"], 2),
                    "Waste_Pct_Mean": round(100.0 * it["wasted_energy_frac"]["mean"], 2),
                })
    for var, it in asr["robustness_sweeps"]["EWMA_Sweep"].items():
        sn_rows.append({
            "Sweep": "EWMA_Sweep_a_day1",
            "Stress": "Dynamic",
            "Param": var,
            "J_Comp_Mean": round(it["j_per_completed"]["mean"], 4),
            "J_Comp_SD": round(it["j_per_completed"]["sd"], 4),
            "Viol_Pct_Mean": round(100.0 * it["violation_rate"]["mean"], 2),
            "Viol_Pct_SD": round(100.0 * it["violation_rate"]["sd"], 2),
            "Waste_Pct_Mean": round(100.0 * it["wasted_energy_frac"]["mean"], 2),
        })
    save_table(pd.DataFrame(sn_rows), "table_sensitivity_and_noise_v3")

    # 7. Branch B1 Complete 6-Block EH Table
    eh = ev["eh"]
    eh_rows = []
    summary_lines.append("\n## Branch B1 Complete 6-Block Stratified EH Results")
    for reg_key in ("nominal_2000mAh_50soc", "tight_reserve_500mAh_15soc"):
        reg = eh["regimes"][reg_key]
        for st in ("Normal", "Medium", "High"):
            for mode in ("NonEH_Disabled", "NonEH_Enabled", "EH_v3_Disabled", "EH_v3_Enabled", "EH_v3_QShield", "EH_v3_CoTrained_QShield"):
                if mode not in reg["summary"][st]:
                    continue
                d = reg["summary"][st][mode]
                eh_rows.append({
                    "Battery_Regime": reg_key,
                    "Stress": st,
                    "Policy": mode,
                    "UE_J_Mean": round(d["ue_energy_j"]["mean"], 2),
                    "UE_J_SD": round(d["ue_energy_j"]["sd"], 2),
                    "J_Comp_Mean": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                    "J_Comp_SD": round(d["ue_energy_per_completed_task_j"]["sd"], 4),
                    "Viol_Pct_Mean": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                    "Viol_Pct_SD": round(100.0 * d["deadline_violation_fraction"]["sd"], 2),
                    "Offl_Pct_Mean": round(100.0 * d["offloaded_fraction"]["mean"], 2),
                    "Term_SOC_Pct_Mean": round(100.0 * d["terminal_mean_soc"]["mean"], 3),
                    "Term_SOC_Pct_SD": round(100.0 * d["terminal_mean_soc"]["sd"], 3),
                    "E_Failures": round(d["energy_failures"]["mean"], 2),
                })
                if mode in ("NonEH_Enabled", "EH_v3_Enabled", "EH_v3_QShield", "EH_v3_CoTrained_QShield"):
                    summary_lines.append(
                        f"- [{reg_key} | {st}] {mode}: UE={d['ue_energy_j']['mean']:.2f}±{d['ue_energy_j']['sd']:.2f}, "
                        f"J/c={d['ue_energy_per_completed_task_j']['mean']:.4f}±{d['ue_energy_per_completed_task_j']['sd']:.4f}, "
                        f"Viol={100*d['deadline_violation_fraction']['mean']:.2f}±{100*d['deadline_violation_fraction']['sd']:.2f}%, "
                        f"SOC={100*d['terminal_mean_soc']['mean']:.3f}%"
                    )
    save_table(pd.DataFrame(eh_rows), "table_eh_v3_6block_10seed_v3")

    # 8. Branch B2 Non-Ideal Battery + Synthetic Indoor 72h ENO & Tight Reserve
    b2 = ev["b2"]
    eno_rows = []
    for prof, pdata in b2["eno_72h_ideal_vs_nonideal"].items():
        for ri, rn in zip(pdata["ideal_battery"], pdata["nonideal_battery"]):
            eno_rows.append({
                "Profile": prof,
                "Mean_Harvest_mA": pdata["mean_harvest_ma"],
                "DeltaStar_Ideal_Pct": round(100.0 * pdata["analytic_delta_star_ideal"], 4),
                "DeltaStar_NonIdeal_Pct": round(100.0 * pdata["analytic_delta_star_nonideal"], 4),
                "Duty_Pct": round(100.0 * ri["duty_cycle"], 2),
                "Ideal_Surv72h": ri["survived_72h_zero_brownout"],
                "Ideal_Depl_h": ri["first_depletion_hour"],
                "Ideal_FinalSOC_Pct": ri["final_soc_pct"],
                "NonIdeal_Surv72h": rn["survived_72h_zero_brownout"],
                "NonIdeal_Depl_h": rn["first_depletion_hour"],
                "NonIdeal_FinalSOC_Pct": rn["final_soc_pct"],
                "Sag_Brownouts": rn["voltage_sag_brownouts"],
            })
    save_table(pd.DataFrame(eno_rows), "table_eh_duty_cycle_eno_72h_v3")

    b2_rows = []
    summary_lines.append("\n## Branch B2 Non-Ideal Battery + Synthetic Indoor Tight Reserve")
    for prof, st_map in b2["tight_reserve_summary"].items():
        for st, mode_map in st_map.items():
            for mode, d in mode_map.items():
                b2_rows.append({
                    "Profile": prof,
                    "Stress": st,
                    "Policy": mode,
                    "UE_J_Mean": round(d["ue_energy_j"]["mean"], 2),
                    "J_Comp_Mean": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                    "J_Comp_SD": round(d["ue_energy_per_completed_task_j"]["sd"], 4),
                    "Viol_Pct_Mean": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                    "Viol_Pct_SD": round(100.0 * d["deadline_violation_fraction"]["sd"], 2),
                    "Term_SOC_Pct": round(100.0 * d["terminal_mean_soc"]["mean"], 3),
                    "Energy_Fail": round(d["energy_failures"]["mean"], 2),
                    "Sag_Brownouts": round(d["voltage_sag_brownouts"]["mean"], 2),
                })
                summary_lines.append(
                    f"- [{prof} | {st}] {mode}: J/c={d['ue_energy_per_completed_task_j']['mean']:.4f}±{d['ue_energy_per_completed_task_j']['sd']:.4f}, "
                    f"Viol={100*d['deadline_violation_fraction']['mean']:.2f}±{100*d['deadline_violation_fraction']['sd']:.2f}%, "
                    f"SOC={100*d['terminal_mean_soc']['mean']:.3f}%, SagBrown={d['voltage_sag_brownouts']['mean']:.1f}"
                )
    save_table(pd.DataFrame(b2_rows), "table_branch_b2_nonideal_eh_v3")

    # 9. Branch A2 PHY/MAC + Beacon Drop
    phy = ev["phy"]
    phy_rows = []
    summary_lines.append("\n## Branch A2 Stochastic 5.2 GHz PHY/MAC")
    for tr in phy["tiers"]:
        for pol in phy["policies"]:
            d = phy["summary"][tr][pol]
            phy_rows.append({
                "Tier": tr,
                "Policy": pol,
                "UE_J_Mean": round(d["ue_energy_j"]["mean"], 2),
                "J_Comp_Mean": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                "J_Comp_SD": round(d["ue_energy_per_completed_task_j"]["sd"], 4),
                "Viol_Pct_Mean": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                "Viol_Pct_SD": round(100.0 * d["deadline_violation_fraction"]["sd"], 2),
                "Waste_Pct": round(100.0 * d["wasted_ue_energy_fraction"]["mean"], 2),
                "Mean_Cphy_Mbps": round(d["mean_c_phy_mbps"]["mean"], 2),
                "Mean_SINR_dB": round(d["mean_sinr_db"]["mean"], 2),
                "ARQ_Retx_Ep": round(d["arq_retransmissions_per_ep"]["mean"], 2),
                "ARQ_Drops_Ep": round(d["arq_drops_per_ep"]["mean"], 2),
            })
            summary_lines.append(
                f"- [{tr}] {pol}: J/c={d['ue_energy_per_completed_task_j']['mean']:.4f}±{d['ue_energy_per_completed_task_j']['sd']:.4f}, "
                f"Viol={100*d['deadline_violation_fraction']['mean']:.2f}±{100*d['deadline_violation_fraction']['sd']:.2f}%, "
                f"Waste={100*d['wasted_ue_energy_fraction']['mean']:.2f}%, SINR={d['mean_sinr_db']['mean']:.1f}dB, "
                f"Cphy={d['mean_c_phy_mbps']['mean']:.2f}Mbps, ARQ_Drops={d['arq_drops_per_ep']['mean']:.2f}"
            )
    for tr, pol_map in phy["beacon_drop_sweep"].items():
        for pol, items in pol_map.items():
            for it in items:
                phy_rows.append({
                    "Tier": f"BeaconDrop_{tr}_p{it['beacon_drop_prob']:.2f}",
                    "Policy": pol,
                    "UE_J_Mean": round(it["ue_energy_j"]["mean"], 2),
                    "J_Comp_Mean": round(it["ue_energy_per_completed_task_j"]["mean"], 4),
                    "J_Comp_SD": round(it["ue_energy_per_completed_task_j"]["sd"], 4),
                    "Viol_Pct_Mean": round(100.0 * it["deadline_violation_fraction"]["mean"], 2),
                    "Viol_Pct_SD": round(100.0 * it["deadline_violation_fraction"]["sd"], 2),
                    "Waste_Pct": round(100.0 * it["wasted_ue_energy_fraction"]["mean"], 2),
                    "Mean_Cphy_Mbps": None,
                    "Mean_SINR_dB": None,
                    "ARQ_Retx_Ep": None,
                    "ARQ_Drops_Ep": None,
                })
    save_table(pd.DataFrame(phy_rows), "table_branch_a2_phy_mac_v3")

    # 10. Scalability & Workload Heterogeneity
    sc = ev["scale"]
    sc_rows = []
    summary_lines.append("\n## Scalability & Workload Heterogeneity")
    for grp, cfg_map in sc["summary"].items():
        for cfg_lbl, cfg in cfg_map.items():
            for st in ("Medium", "High"):
                for pol in sc["policies"]:
                    d = cfg[st][pol]
                    sc_rows.append({
                        "Group": grp,
                        "Config": cfg_lbl,
                        "N_UE": cfg["n_ue"],
                        "N_Edge": cfg["n_edge"],
                        "Arr_Prob": cfg["arrive_prob"],
                        "D_max": cfg["d_max"],
                        "Stress": st,
                        "Policy": pol,
                        "J_Comp_Mean": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                        "J_Comp_SD": round(d["ue_energy_per_completed_task_j"]["sd"], 4),
                        "Viol_Pct_Mean": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                        "Viol_Pct_SD": round(100.0 * d["deadline_violation_fraction"]["sd"], 2),
                        "Latency_ms": round(d["decision_latency_ms"]["mean"], 4),
                    })
                    if st == "Medium" and pol in ("Greedy_Rule", "Lyapunov_DPP", "Stress_QECO_Aligned", "Binary_SafeRL", "Q_Shield_CoTrained", "Q_Shield_CoTrained_EWMA"):
                        summary_lines.append(
                            f"- [{grp}:{cfg_lbl}|Med] {pol}: J/c={d['ue_energy_per_completed_task_j']['mean']:.4f}, "
                            f"Viol={100*d['deadline_violation_fraction']['mean']:.2f}%, lat={d['decision_latency_ms']['mean']:.3f}ms"
                        )
    save_table(pd.DataFrame(sc_rows), "table_scalability_workload_v3")

    # 11. Compute Footprint & Host-CPU Latency
    foot = ev["foot"]
    f_rows = []
    for k, v in foot["model_footprints"].items():
        if isinstance(v, dict):
            f_rows.append({"Component": k, **{kk: vv for kk, vv in v.items()}})
    for k, v in foot["single_thread_cpu_latency_ms"].items():
        f_rows.append({"Component": f"Latency_{k}", **v})
    save_table(pd.DataFrame(f_rows), "table_compute_footprint_v3")

    summary_txt = "\n".join(summary_lines) + "\n"
    (TAB_DIR / "v3_executive_summary.md").write_text(summary_txt, encoding="utf-8")
    return summary_txt


# ---------------------------------------------------------------------------
# Vector Diagram + Data Figures (300-DPI PDF + PNG)
# ---------------------------------------------------------------------------

def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png")
    plt.close(fig)


def _draw_box(ax, x, y, w, h, title, body, fc="#f0f4fa", ec="#2b4c7e", title_fc="#2b4c7e", title_fs=7.6, body_fs=6.4):
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.2,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h - 0.032, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_fc)
    ax.text(x + w / 2, y + h / 2 - 0.022, body, ha="center", va="center", fontsize=body_fs, color="#1f2937", linespacing=1.25)


def build_diagrams() -> None:
    # Fig 1: Dual-Regime Architecture
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _draw_box(
        ax, 0.03, 0.62, 0.42, 0.32,
        "Branch A1: Macroscopic Traffic-Proxy Stress",
        "Vienna Smart-Factory Captures (a_day1, s_day1)\n"
        "C_eff(M) = C_nom * max(M^-0.5, 0.25)\n"
        "Normal (14.0), Medium (8.49), High (6.33), Extreme-OOD (4.50)\n"
        "+ Chronological bursts, R1 step-drop, R2 noise, R3 osc.",
        fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a",
    )
    _draw_box(
        ax, 0.55, 0.62, 0.42, 0.32,
        "Branch A2: Stochastic 5.2 GHz Wireless PHY/MAC",
        "Log-distance PL (n=2.8, 4 dB shadow) + AR(1) Rician/Rayleigh\n"
        "Ext. interference + intra-cell leakage + MAC contention eta_MAC\n"
        "7-tier MCS (0-16 Mbps) + SINR PER outage + N_ARQ=3 retries\n"
        "+ 100 ms control-plane beacon-drop sweep (0-100%)",
        fc="#f0fdf4", ec="#15803d", title_fc="#14532d",
    )
    _draw_box(
        ax, 0.24, 0.33, 0.52, 0.21,
        "Shared Discrete-Slot IIoT-MEC Core + Power-Time Accounting",
        "N_UE endpoints, N_edge servers (equal CPU sharing), slot dt = 0.1 s, deadline D_max\n"
        "Policy-preserving power-time ledger (P_loc=2.0 W, P_tx=2.3 W, P_idle=0.1 W, P_edge=5.0 W)\n"
        "SLA metrics: J/Completed Task (E_bar_comp), Goodput (G), Wasted Energy Fraction (W_waste)",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f",
    )
    _draw_box(
        ax, 0.03, 0.04, 0.42, 0.22,
        "Branch B1: Ideal Outdoor Solar EH (EH-QECO v3)",
        "93,438 UCLM outdoor solar records (40d train / 13d val / 13d test)\n"
        "Ideal Coulomb counting (eta=0.95), Lyapunov SOC-barrier reward\n"
        "Nominal (2000 mAh, 50%) & Tight (500 mAh, 15%), 72h ENO boundary",
        fc="#fdf2f8", ec="#be185d", title_fc="#831843",
    )
    _draw_box(
        ax, 0.55, 0.04, 0.42, 0.22,
        "Branch B2: Non-Ideal Battery & Synthetic Indoor",
        "Nonlinear V_OC(SOC), R_int (0.15/0.30 Ohm), voltage sag, V_cut=3.0 V\n"
        "Upstream MPPT efficiency (eta_MPPT=0.85)\n"
        "Synthetic indoor attenuations (10% & 2% outdoor + 0.5 mA floor)",
        fc="#fef2f2", ec="#b91c1c", title_fc="#7f1d1d",
    )
    for x0, y0, x1, y1 in (
        (0.24, 0.62, 0.38, 0.54),
        (0.76, 0.62, 0.62, 0.54),
        (0.24, 0.26, 0.38, 0.33),
        (0.76, 0.26, 0.62, 0.33),
    ):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="<->", lw=1.3, color="#374151"))
    ax.set_title("Dual-Regime Experimental Architecture: Separated Finite-Battery (A1/A2) and Solar EH (B1/B2) Branches", fontweight="bold")
    _save_fig(fig, "fig1_system_architecture_v3")

    # Fig 2: Unified Two-Stage Q-Shield Architecture
    fig, ax = plt.subplots(figsize=(10.6, 4.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _draw_box(
        ax, 0.02, 0.54, 0.43, 0.39,
        "Stage 1: Offline Shield-in-the-Loop Co-Training",
        "9-feature cap-cond. D3QN (9->64->64->(1,3), 5,060 params)\n"
        "Curriculum: C in [5.5, 14.5] + 25% live EWMA + 2-10% jitter\n"
        "Masked Double-DQN target: argmax over F(s_{t+1})\n"
        "Aligned reward: -E_UE - 1.0*E_waste - 3.5*I[viol] - 0.03*D_tot",
        fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=7.5, body_fs=6.1,
    )
    _draw_box(
        ax, 0.02, 0.07, 0.43, 0.35,
        "Zero-Retrain Fallback Mode (Frozen Legacy)",
        "Bypasses Stage 1 for frozen 20-UE QECO D3QN-LSTM weights\n"
        "Nominal capacity trust decay: g_nom = min(1, C_hat/C_nom)^2\n"
        "Delivers minimum J/Completed with zero offline retraining",
        fc="#f3f4f6", ec="#4b5563", title_fc="#1f2937", title_fs=7.5, body_fs=6.1,
    )
    _draw_box(
        ax, 0.52, 0.43, 0.46, 0.50,
        "Stage 2: Runtime Decision-Time Shielding (<0.08 ms CPU)",
        "1. Non-mutating FIFO lookahead over {0..N_edge}, O((1+N_edge)*D_max)\n"
        "2. If F != empty: Envelope g_env(C_hat) * Innovation g_inn(iota_bar)\n"
        "   Score(a) = E_hat(a) + lambda_bal*u_hat_e(a) - gamma_Q*A_tilde_Q(s,a)\n"
        "3. If F == empty: Infeasible-task waste-minimization fallback\n"
        "   a*_infeas = argmin [E_hat_waste(a) + lambda_blk * B_hat(a)]",
        fc="#f0fdf4", ec="#15803d", title_fc="#14532d", title_fs=7.5, body_fs=6.0,
    )
    _draw_box(
        ax, 0.52, 0.07, 0.46, 0.25,
        "Zero-Oracle Asymmetric EWMA + 100 ms Beacon",
        "Active TX: r = v/(f*dt) -> alpha_down=0.50, alpha_up=0.25, beta=0.40\n"
        "Idle UEs: 15% blend with cell 100 ms beacon (drop-resilient)",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=7.4, body_fs=6.0,
    )
    ax.annotate("", xy=(0.515, 0.69), xytext=(0.455, 0.72), arrowprops=dict(arrowstyle="->", lw=1.5, color="#1d4ed8"))
    ax.annotate("", xy=(0.515, 0.52), xytext=(0.455, 0.26), arrowprops=dict(arrowstyle="->", lw=1.5, linestyle="--", color="#4b5563"))
    ax.annotate("", xy=(0.75, 0.425), xytext=(0.75, 0.325), arrowprops=dict(arrowstyle="<->", lw=1.5, color="#b45309"))
    ax.set_title("Unified Two-Stage Q-Shield Architecture (Co-Trained & Zero-Retrain Modes)", fontweight="bold")
    _save_fig(fig, "fig2_qshield_architecture_v3")

    # Fig 3: Runtime Decision Flowchart
    fig, ax = plt.subplots(figsize=(9.8, 4.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _draw_box(ax, 0.26, 0.75, 0.48, 0.20, "Task Arrival (s, d, D_max) & Raw Policy Q(s_t, a)",
              "Query policy Q-values & causal FIFO lookahead over a in {0..N_edge}",
              fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=7.6, body_fs=6.3)
    _draw_box(ax, 0.31, 0.49, 0.38, 0.16, "Feasible Set F(s_t) != empty ?",
              "At least one route completes <= t + D_max - 1",
              fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=7.6, body_fs=6.3)
    _draw_box(ax, 0.02, 0.07, 0.45, 0.31, "YES: Envelope/Innovation-Gated Scoring",
              "Normalize A_tilde_Q in [0,1] across F\n"
              "gamma_Q = gamma_base * g_cap(C_hat) * g_inn(iota_bar)\n"
              "argmin [E_hat(a) + 0.06*u_hat_e(a) - gamma_Q*A_tilde_Q]\n"
              "(default lambda_slack = 0; tie-break: a0, edge load)",
              fc="#f0fdf4", ec="#15803d", title_fc="#14532d", title_fs=7.5, body_fs=6.1)
    _draw_box(ax, 0.53, 0.07, 0.45, 0.31, "NO: Infeasible Waste-Minimization Fallback",
              "Do NOT blindly retain doomed nominal offload\n"
              "Evaluate pre-expiry waste E_hat_waste(a) & blocking B_hat(a)\n"
              "Select argmin [E_hat_waste(a) + 0.04 * B_hat(a)]\n"
              "(preserves UE battery & clears queues for next arrivals)",
              fc="#fef2f2", ec="#b91c1c", title_fc="#7f1d1d", title_fs=7.5, body_fs=6.1)
    ax.annotate("", xy=(0.50, 0.65), xytext=(0.50, 0.75), arrowprops=dict(arrowstyle="->", lw=1.4, color="#374151"))
    ax.annotate("", xy=(0.25, 0.38), xytext=(0.40, 0.49), arrowprops=dict(arrowstyle="->", lw=1.4, color="#15803d"))
    ax.annotate("", xy=(0.75, 0.38), xytext=(0.60, 0.49), arrowprops=dict(arrowstyle="->", lw=1.4, color="#b91c1c"))
    ax.text(0.28, 0.44, "F != empty", fontsize=7.5, fontweight="bold", color="#15803d")
    ax.text(0.66, 0.44, "F == empty", fontsize=7.5, fontweight="bold", color="#b91c1c")
    ax.set_title("Q-Shield Stage 2 Runtime Decision Flowchart", fontweight="bold")
    _save_fig(fig, "fig3_qshield_flowchart_v3")


def build_data_figures(ev: dict) -> None:
    dyn = ev["dyn"]
    sweep = ev["sweep"]
    stress = ev["stress"]
    asr = ev["asr"]
    eh = ev["eh"]
    phy = ev["phy"]
    b2 = ev["b2"]
    sc = ev["scale"]

    # --- Fig 4: EWMA Workflow & Empirical R1 Tracking ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5))
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    _draw_box(ax1, 0.04, 0.58, 0.92, 0.36, "Per-UE Causal Service Observation (Active TX UEs)",
              "Realized rate r_{t,u} = clip(v_{t,u} / (f_{t,u}*dt), 1.0, 28.0)\n"
              "Asymmetric EWMA: alpha_down=0.50 (drop), alpha_up=0.25 (recovery)\n"
              "Innovation filter: iota_bar = 0.60*iota_bar + 0.40*|r - C_hat|/max(C_hat, 1)",
              fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a")
    _draw_box(ax1, 0.03, 0.10, 0.94, 0.36, "100 ms Cell-Level AP Beacon Sync (Idle UEs)",
              "Cell r_cell updates (C_bar, iota_cell) every 100 ms (160-320 bps)\n"
              "Idle UEs blend 15%: C_hat <- 0.85*C_hat + 0.15*C_bar\n"
              "Beacon drop p_drop: active TX unaffected; idle holds prior state",
              fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=7.3, body_fs=6.0)
    ax1.annotate("", xy=(0.50, 0.46), xytext=(0.50, 0.58), arrowprops=dict(arrowstyle="<->", lw=1.4, color="#374151"))
    ax1.set_title("(a) Decentralized Asymmetric EWMA & Beacon Sync")

    trk = dyn["summary"]["R1_StepDrop"]["ewma_tracking_trajectory"]
    slots = np.array(trk["slots"])
    c_true = np.array(trk["true_capacity"])
    c_est = np.array(trk["estimated_capacity_mean"])
    c_sd = np.array(trk["estimated_capacity_sd"])
    inn = np.array(trk["innovation_mean"])
    ax2.plot(slots, c_true, "k--", lw=1.5, label="True $C_{\\mathrm{eff}}(t)$")
    ax2.plot(slots, c_est, "-", color="#1d4ed8", lw=1.6, label="Online EWMA $\\hat{C}(t)$ (Mean)")
    ax2.fill_between(slots, c_est - c_sd, c_est + c_sd, color="#1d4ed8", alpha=0.18, label="$\\pm 1$ Seed SD")
    ax2.set_xlabel("Slot Index $t$ ($\\Delta t = 0.1$ s)")
    ax2.set_ylabel("Capacity (units/s)", color="#1d4ed8")
    ax2.set_title("(b) R1 Step-Drop Empirical Tracking (10 Seeds)")
    ax2.grid(True, alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(slots, inn, ":", color="#dc2626", lw=1.4, label="Innovation $\\bar{\\iota}(t)$")
    ax2_r.set_ylabel("Normalized Innovation $\\bar{\\iota}(t)$", color="#dc2626")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=6.5)
    plt.tight_layout()
    _save_fig(fig, "fig4_online_ewma_workflow_v3")

    # --- Fig 5: 15-Point Operating-Region Sweep ---
    sw = sweep["sweep"]
    caps = [r["capacity"] for r in sw]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    ax1.plot(caps, [100.0 * r["Original_QECO"]["matched_full_work_saving_fraction"]["mean"] for r in sw],
             "s-", color="#1f77b4", label="Original QECO (Matched)")
    ax1.plot(caps, [100.0 * r["Q_Shield_ZeroRetrain"]["matched_full_work_saving_fraction"]["mean"] for r in sw],
             "o-", color="#d62728", label="Q-Shield Zero-Retrain")
    ax1.plot(caps, [100.0 * r["Q_Shield_CoTrained"]["matched_full_work_saving_fraction"]["mean"] for r in sw],
             "P-", color="#2ca02c", label="Q-Shield Co-Trained")
    ax1.axhline(0.0, color="black", linestyle=":", lw=1.0)
    for d_val, c_star, col in ((0.297, 10.0673, "#15803d"), (0.397, 7.5315, "#7e22ce")):
        ax1.axvline(c_star, color=col, linestyle="--", lw=1.0, label=f"Analytic $C^*({d_val})={c_star:.2f}$")
    ax1.invert_xaxis()
    ax1.set_xlabel("Effective Transmission Capacity $C_{\\mathrm{eff}}$ (units/s)")
    ax1.set_ylabel("Matched Full-Work Energy Saving (%)")
    ax1.set_title("(a) Analytic vs. Empirical Energy Crossover")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=6.4)

    for pol, style, lbl in (
        ("Original_QECO", "s--", "Original QECO"),
        ("Nominal_QECO_Fixed", "v--", "Nominal-QECO-Fixed"),
        ("Greedy_Rule", "^:", "Greedy-Rule"),
        ("CMDP_DRL", "d-.", "CMDP-DRL"),
        ("Lyapunov_DPP", "*-.", "Lyapunov-DPP"),
        ("Stress_QECO_Aligned", "h:", "Stress-QECO-Aligned"),
        ("Q_Shield_ZeroRetrain", "o-", "Q-Shield (Zero-Retrain)"),
        ("Q_Shield_CoTrained", "P-", "Q-Shield (Co-Trained)"),
    ):
        ax2.plot(caps, [r[pol]["ue_energy_per_completed_task_j"]["mean"] for r in sw], style, label=lbl, markersize=3.8)
    al_j = stress["summary"]["Normal"]["Always_Local"]["ue_energy_per_completed_task_j"]["mean"]
    ax2.axhline(al_j, color="gray", linestyle="--", lw=1.0, label=f"Always-Local ({al_j:.2f} J/c)")
    ax2.invert_xaxis()
    ax2.set_xlabel("Effective Transmission Capacity $C_{\\mathrm{eff}}$ (units/s)")
    ax2.set_ylabel("UE Energy per Completed Task (J/task)")
    ax2.set_title("(b) SLA-Adjusted Efficiency (10-Seed Sweep)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=6.2, ncol=2)
    plt.tight_layout()
    _save_fig(fig, "fig5_operating_region_sweep_v3")

    # --- Fig 6: Static 10-Seed Comparison (10 Representative Policies) ---
    regimes = ["Normal", "Medium", "High", "Extreme_OOD"]
    reg_labels = ["Normal\n(14.0)", "Medium\n(8.49)", "High\n(6.33)", "Ext.-OOD\n(4.50)"]
    pols = [
        "Original_QECO", "Nominal_QECO_Fixed", "Always_Local", "Greedy_Rule",
        "Stress_QECO_Aligned", "CMDP_DRL", "Lyapunov_DPP", "Binary_SafeRL",
        "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained",
    ]
    cols = ["#4c78a8", "#72b7b2", "#9e9e9e", "#f58518", "#54a24b", "#b279a2", "#ff9da6", "#9c755f", "#e45756", "#1f2937"]
    x = np.arange(len(regimes))
    width = 0.082
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    specs = [
        ("ue_energy_per_completed_task_j", "UE Energy / Completed (J)", 1.0, "(a) SLA-Adjusted Energy (J/task)"),
        ("deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) Deadline Violation Rate"),
        ("wasted_ue_energy_fraction", "Wasted UE Energy (%)", 100.0, "(c) Wasted Energy on Failed Tasks"),
    ]
    for ax, (mk, yl, sc_val, tit) in zip(axes, specs):
        for idx, (pol, col) in enumerate(zip(pols, cols)):
            means = [stress["summary"][r][pol][mk]["mean"] * sc_val for r in regimes]
            errs = [(stress["summary"][r][pol][mk]["ci95"][1] - stress["summary"][r][pol][mk]["mean"]) * sc_val for r in regimes]
            ax.bar(x + (idx - 4.5) * width, means, width, yerr=errs, capsize=1.5, label=POLICY_LABELS.get(pol, pol), color=col, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(reg_labels)
        ax.set_ylabel(yl)
        ax.set_title(tit)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylim(0, 2.58)
    axes[0].legend(loc="upper left", fontsize=5.8, ncol=2)
    plt.tight_layout()
    _save_fig(fig, "fig6_static_baselines_10seed_v3")

    # --- Fig 7: Dynamic Smart-Factory Bursts & R1/R3 ---
    scs = ["a_day1_validation_burst", "s_day1_validation_burst", "R1_StepDrop", "R3_AdversarialOsc"]
    sc_lbls = ["a_day1 Burst", "s_day1 Burst", "R1 Step-Drop", "R3 Adv. Osc."]
    d_pols = [
        ("Original_QECO", "Orig. QECO", "#4c78a8"),
        ("Greedy_Oracle", "Greedy (Oracle)", "#f58518"),
        ("Stress_QECO_Aligned_Oracle", "Stress-Aligned", "#54a24b"),
        ("CMDP_DRL_Oracle", "CMDP-DRL", "#b279a2"),
        ("Lyapunov_DPP_Oracle", "Lyapunov-DPP", "#ff9da6"),
        ("Binary_SafeRL_Oracle", "Binary-SafeRL", "#9c755f"),
        ("Q_Shield_ZeroRetrain_Oracle", "Q-Shield Zero-R (Or.)", "#e45756"),
        ("Q_Shield_CoTrained_Oracle", "Q-Shield Co-Tr. (Or.)", "#1f2937"),
        ("Q_Shield_CoTrained_EWMA", "Q-Shield Co-Tr. (EWMA)", "#16a34a"),
    ]
    xd = np.arange(len(scs))
    wd = 0.09
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.6))
    for ax, mk, yl, sc_val, tit in (
        (ax1, "ue_energy_per_completed_task_j", "UE Energy / Completed (J)", 1.0, "(a) Dynamic Traces: J / Completed Task"),
        (ax2, "deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) Dynamic Traces: Deadline Violation Rate"),
    ):
        for idx, (pol, lbl, col) in enumerate(d_pols):
            means = [dyn["summary"][s][pol][mk]["mean"] * sc_val for s in scs]
            errs = [(dyn["summary"][s][pol][mk]["ci95"][1] - dyn["summary"][s][pol][mk]["mean"]) * sc_val for s in scs]
            ax.bar(xd + (idx - 4.0) * wd, means, wd, yerr=errs, capsize=1.5, label=lbl, color=col, alpha=0.92)
        ax.set_xticks(xd)
        ax.set_xticklabels(sc_lbls)
        ax.set_ylabel(yl)
        ax.set_title(tit)
        ax.grid(True, axis="y", alpha=0.3)
    ax1.set_ylim(0, 1.52)
    ax1.legend(loc="upper left", fontsize=6.0, ncol=2)
    plt.tight_layout()
    _save_fig(fig, "fig7_dynamic_traces_10seed_v3")

    # --- Fig 8: Ablation, Envelope OOD, R2 Noise, 72h ENO ---
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10.2, 6.8))
    abl = asr["ablation_ladder"]
    stgs = abl["stage_order"]
    short_stgs = ["L0", "L1", "L2", "L3", "L3b", "L4", "L5", "L6"]
    xa = np.arange(len(stgs))
    ax1.bar(xa - 0.18, [100 * abl["summary"]["Medium"][s]["violation_rate"]["mean"] for s in stgs], 0.36, label="Medium Viol. (%)", color="#4c78a8")
    ax1.bar(xa + 0.18, [100 * abl["summary"]["High"][s]["violation_rate"]["mean"] for s in stgs], 0.36, label="High Viol. (%)", color="#e45756")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(short_stgs)
    ax1.set_ylabel("Deadline Violation Rate (%)")
    ax1.set_title("(a) 8-Stage Reconciled Ablation Ladder (10 Seeds)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend()

    g_on = asr["hyperparameter_sensitivity"]["gamma_in_cotrained_envelope"]["Extreme_OOD"]
    g_off = asr["hyperparameter_sensitivity"]["gamma_in_cotrained_ungated"]["Extreme_OOD"]
    ax2.plot([x["param"] for x in g_on], [x["j_per_completed"]["mean"] for x in g_on], "o-", color="#16a34a", label="Envelope Gate ON")
    ax2.plot([x["param"] for x in g_off], [x["j_per_completed"]["mean"] for x in g_off], "s--", color="#dc2626", label="Envelope Gate OFF")
    ax2.set_xlabel("$\\gamma_{\\mathrm{in}}$")
    ax2.set_ylabel("J / Completed at Extreme-OOD ($C=4.5$)")
    ax2.set_title("(b) Envelope OOD Protection (10 Seeds $\\times$ 20 Ep)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    for pol, st_fmt, lbl, col in (
        ("Q_Shield_CoTrained_Noisy", "o-", "Q-Shield (Co-Trained)", "#1f2937"),
        ("Q_Shield_Noisy", "s-", "Q-Shield (Zero-Retrain)", "#e45756"),
        ("Greedy_Noisy", "^:", "Greedy-Rule", "#f58518"),
        ("Stress_QECO_Aligned_Noisy", "d--", "Stress-QECO-Aligned", "#54a24b"),
    ):
        items = asr["robustness_sweeps"]["R2_NoisyCap"]["Medium"][pol]
        ax3.plot([100 * it["sigma"] for it in items], [100 * it["violation_rate"]["mean"] for it in items], st_fmt, color=col, label=lbl)
    ax3.set_xlabel("Capacity Estimation Noise $\\sigma$ (%)")
    ax3.set_ylabel("Medium-Stress Violations (%)")
    ax3.set_title("(c) R2 Noise Robustness (10 Seeds $\\times$ 20 Ep)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=6.5)

    for prof, st_fmt, lbl, col in (
        ("Outdoor_100pct", "o-", "Outdoor 100% (Ideal)", "#16a34a"),
        ("Synthetic_Indoor_10pct", "^:", "Synth. Indoor 10% (NonIdeal)", "#f58518"),
        ("Synthetic_Indoor_2pct", "d--", "Synth. Indoor 2% (NonIdeal)", "#dc2626"),
    ):
        key = "ideal_battery" if prof == "Outdoor_100pct" else "nonideal_battery"
        rows_b = b2["eno_72h_ideal_vs_nonideal"][prof][key]
        ax4.plot([100 * r["duty_cycle"] for r in rows_b], [r["final_soc_pct"] for r in rows_b], st_fmt, color=col, label=lbl)
    rows_no = b2["eno_72h_ideal_vs_nonideal"]["Outdoor_100pct"]["nonideal_battery"]
    ax4.plot([100 * r["duty_cycle"] for r in rows_no], [r["final_soc_pct"] for r in rows_no], "s--", color="#2563eb", label="Outdoor 100% (NonIdeal)")
    ax4.set_xscale("log")
    ax4.set_xlabel("Duty Cycle (%) [log scale]")
    ax4.set_ylabel("72h Terminal Battery SOC (%)")
    ax4.set_title("(d) 72h ENO: Ideal vs. Non-Ideal & Synthetic Indoor")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=6.3)
    plt.tight_layout()
    _save_fig(fig, "fig8_ablation_sens_robust_v3")

    # --- Fig 9: Branch A2 PHY/MAC & Beacon Drop ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.6))
    p_tiers = ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]
    pt_lbls = ["PHY\nNorm", "PHY\nMed", "PHY\nHigh", "PHY\nBurst"]
    p_pols = [
        ("Original_QECO", "Orig. QECO", "#4c78a8"),
        ("Greedy_Rule_EWMA", "Greedy (EWMA)", "#f58518"),
        ("Stress_QECO_Aligned_EWMA", "Stress-Aligned (EWMA)", "#54a24b"),
        ("CMDP_DRL_EWMA", "CMDP-DRL (EWMA)", "#b279a2"),
        ("Lyapunov_DPP_EWMA", "Lyapunov-DPP (EWMA)", "#ff9da6"),
        ("Binary_SafeRL_EWMA", "Binary-SafeRL (EWMA)", "#9c755f"),
        ("Q_Shield_ZeroRetrain_EWMA", "Q-Shield Zero-R (EWMA)", "#e45756"),
        ("Q_Shield_CoTrained_EWMA", "Q-Shield Co-Tr. (EWMA)", "#16a34a"),
        ("Q_Shield_CoTrained_OraclePHY", "Q-Shield Co-Tr. (CSI)", "#1f2937"),
    ]
    xp = np.arange(len(p_tiers))
    wp = 0.09
    for ax, mk, yl, sc_val, tit in (
        (ax1, "ue_energy_per_completed_task_j", "UE Energy / Completed (J)", 1.0, "(a) PHY/MAC: J / Completed Task"),
        (ax2, "deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) PHY/MAC: Violation Rate"),
    ):
        for idx, (pol, lbl, col) in enumerate(p_pols):
            means = [phy["summary"][tr][pol][mk]["mean"] * sc_val for tr in p_tiers]
            errs = [(phy["summary"][tr][pol][mk]["ci95"][1] - phy["summary"][tr][pol][mk]["mean"]) * sc_val for tr in p_tiers]
            ax.bar(xp + (idx - 4.0) * wp, means, wp, yerr=errs, capsize=1.5, label=lbl, color=col, alpha=0.92)
        ax.set_xticks(xp)
        ax.set_xticklabels(pt_lbls)
        ax.set_ylabel(yl)
        ax.set_title(tit)
        ax.grid(True, axis="y", alpha=0.3)
    ax1.set_ylim(0, 5.45)
    ax1.legend(loc="upper left", fontsize=5.6, ncol=2)

    for pol, st_fmt, lbl, col in (
        ("Q_Shield_CoTrained_EWMA", "o-", "Q-Shield Co-Trained", "#16a34a"),
        ("Q_Shield_ZeroRetrain_EWMA", "s-", "Q-Shield Zero-Retrain", "#e45756"),
        ("Greedy_Rule_EWMA", "^:", "Greedy-Rule", "#f58518"),
        ("Stress_QECO_Aligned_EWMA", "d--", "Stress-QECO-Aligned", "#54a24b"),
    ):
        items = phy["beacon_drop_sweep"]["PHY_Dynamic_Burst"][pol]
        ax3.plot([100 * it["beacon_drop_prob"] for it in items], [100 * it["deadline_violation_fraction"]["mean"] for it in items], st_fmt, color=col, label=lbl)
    ax3.set_xlabel("Beacon Drop Probability $p_{\\mathrm{drop}}$ (%)")
    ax3.set_ylabel("Deadline Violations (%)")
    ax3.set_title("(c) Beacon-Drop Resilience (PHY_Dynamic_Burst)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=6.3)
    plt.tight_layout()
    _save_fig(fig, "fig9_phy_mac_and_beacon_v3")

    # --- Fig 10: Branch B1 6-Block, Branch B2 Non-Ideal, and Scalability ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.6))
    b1_blocks = [
        ("nominal_2000mAh_50soc", "Normal", "Nom\nNorm"),
        ("nominal_2000mAh_50soc", "Medium", "Nom\nMed"),
        ("nominal_2000mAh_50soc", "High", "Nom\nHigh"),
        ("tight_reserve_500mAh_15soc", "Normal", "Tight\nNorm"),
        ("tight_reserve_500mAh_15soc", "Medium", "Tight\nMed"),
        ("tight_reserve_500mAh_15soc", "High", "Tight\nHigh"),
    ]
    xb = np.arange(len(b1_blocks))
    wb = 0.20
    for idx, (m_key, lbl, col) in enumerate((
        ("NonEH_Enabled", "Non-EH Retr.", "#4c78a8"),
        ("EH_v3_Enabled", "EH-QECO v3", "#54a24b"),
        ("EH_v3_QShield", "EH-v3 + Q-Shield", "#e45756"),
        ("EH_v3_CoTrained_QShield", "EH-v3 + Co-Tr.", "#1f2937"),
    )):
        vals = [100.0 * eh["regimes"][rg]["summary"][st][m_key]["deadline_violation_fraction"]["mean"] for rg, st, _ in b1_blocks]
        ax1.bar(xb + (idx - 1.5) * wb, vals, wb, label=lbl, color=col)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([x[2] for x in b1_blocks], fontsize=7.0)
    ax1.set_ylabel("Deadline Violations (%)")
    ax1.set_title("(a) Branch B1: Full 6-Block EH Matrix")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=6.0)

    b2_profs = ["Outdoor_100pct", "Synthetic_Indoor_10pct", "Synthetic_Indoor_2pct"]
    b2_lbls = ["Outdoor\n100%", "Synth. Ind.\n10%", "Synth. Ind.\n2%"]
    xb2 = np.arange(len(b2_profs))
    for idx, (m_key, lbl, col) in enumerate((
        ("NonEH_Enabled", "Non-EH Retr.", "#4c78a8"),
        ("EH_v3_Enabled", "EH-QECO v3", "#54a24b"),
        ("EH_v3_QShield", "EH-v3 + Q-Shield", "#e45756"),
        ("EH_v3_CoTrained_QShield", "EH-v3 + Co-Tr.", "#1f2937"),
    )):
        vals = [100.0 * b2["tight_reserve_summary"][pr]["High"][m_key]["deadline_violation_fraction"]["mean"] for pr in b2_profs]
        ax2.bar(xb2 + (idx - 1.5) * wb, vals, wb, label=lbl, color=col)
    ax2.set_xticks(xb2)
    ax2.set_xticklabels(b2_lbls)
    ax2.set_ylabel("High-Stress Violations (%)")
    ax2.set_title("(b) Branch B2: Non-Ideal Tight Reserve (High)")
    ax2.set_ylim(0, 34.5)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=6.0)

    sc_cfgs = ["UE20_E2", "UE40_E4", "UE60_E6", "UE40_E2"]
    xsc = np.arange(len(sc_cfgs))
    for idx, (pol, lbl, col) in enumerate((
        ("Greedy_Rule", "Greedy-Rule", "#f58518"),
        ("Lyapunov_DPP", "Lyapunov-DPP", "#ff9da6"),
        ("Stress_QECO_Aligned", "Stress-Aligned", "#54a24b"),
        ("Binary_SafeRL", "Binary-SafeRL", "#9c755f"),
        ("Q_Shield_CoTrained", "Q-Shield Co-Tr.", "#1f2937"),
    )):
        vals = [100.0 * sc["summary"]["scale"][c]["Medium"][pol]["deadline_violation_fraction"]["mean"] for c in sc_cfgs]
        ax3.bar(xsc + (idx - 2.0) * 0.16, vals, 0.16, label=lbl, color=col)
    ax3.set_xticks(xsc)
    ax3.set_xticklabels(["(20,2)", "(40,4)", "(60,6)", "(40,2)"])
    ax3.set_ylabel("Medium-Stress Violations (%)")
    ax3.set_title("(c) Scalability Across $(N_{\\mathrm{UE}}, N_{\\mathrm{edge}})$")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=6.0)
    plt.tight_layout()
    _save_fig(fig, "fig10_branch_b_and_scalability_v3")


def main() -> None:
    ev = {
        "stress": json.loads((EVID / "unified_stress_benchmark_10seed_v3.json").read_text(encoding="utf-8")),
        "sweep": json.loads((EVID / "capacity_sweep_15pt_v3.json").read_text(encoding="utf-8")),
        "dyn": json.loads((EVID / "dynamic_traffic_trace_10seed_v3.json").read_text(encoding="utf-8")),
        "asr": json.loads((EVID / "qshield_ablation_sensitivity_robustness_v3.json").read_text(encoding="utf-8")),
        "eh": json.loads((EVID / "eh_v3_10seed_stratified_v3.json").read_text(encoding="utf-8")),
        "eno": json.loads((EVID / "eh_duty_cycle_eno_72h.json").read_text(encoding="utf-8")),
        "phy": json.loads((EVID / "phy_mac_validation_10seed_v3.json").read_text(encoding="utf-8")),
        "b2": json.loads((EVID / "nonideal_eh_sensitivity_v3.json").read_text(encoding="utf-8")),
        "scale": json.loads((EVID / "scalability_workload_v3.json").read_text(encoding="utf-8")),
        "foot": json.loads((EVID / "compute_footprint_audit.json").read_text(encoding="utf-8")),
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_all_tables(ev)
    build_diagrams()
    build_data_figures(ev)
    print(f"Generated all v3 tables in {TAB_DIR} and 300-DPI vector figures in {FIG_DIR}!")


if __name__ == "__main__":
    main()
