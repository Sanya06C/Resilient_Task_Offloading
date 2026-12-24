"""Generate unified v2 publication tables (CSV/MD/LaTeX) and IEEE vector figures (PDF/PNG)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "publication" / "evidence_v2"
TAB_DIR = ROOT / "publication" / "tables_v2"
FIG_DIR = ROOT / "publication" / "figures_v2"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

POLICY_LABELS = {
    "Original_QECO": "Original QECO (Frozen)",
    "Always_Local": "Always-Local",
    "Fixed_Edge_0": "Fixed-Edge-0",
    "Greedy_Rule": "Greedy-Rule",
    "Old_Selector": "Baseline Selector",
    "Stress_QECO": "Stress-QECO (Unshielded 10-Seed)",
    "Q_Shield_NoQ": "Q-Shield (No-Q Ablation)",
    "Q_Shield_NaiveStack": "Q-Shield (Naive Stack)",
    "Q_Shield_Full": "Q-Shield (Zero-Retrain)",
    "Q_Shield_Online": "Q-Shield (Zero-Retrain EWMA)",
    "Q_Shield_CoTrained": "Q-Shield (Co-Trained)",
    "Q_Shield_CoTrained_Online": "Q-Shield (Co-Trained EWMA)",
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


def build_tables(stress_data: dict, dyn_data: dict, eh_data: dict, eno_data: dict) -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Unified 10-seed primary comparison table
    rows = []
    for stress in ("Normal", "Medium", "High", "Extreme_OOD"):
        for pol, label in POLICY_LABELS.items():
            if pol not in stress_data["summary"][stress]:
                continue
            d = stress_data["summary"][stress][pol]
            rows.append({
                "Stress": stress.replace("_", " "),
                "Policy": label,
                "UE_Energy_J_Mean": round(d["ue_energy_j"]["mean"], 3),
                "UE_Energy_J_SD": round(d["ue_energy_j"]["sd"], 3),
                "System_Energy_J_Mean": round(d["system_energy_j"]["mean"], 3),
                "TX_Energy_J_Mean": round(d["tx_energy_j"]["mean"], 3),
                "J_per_Completed_Task": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                "J_per_Completed_SD": round(d["ue_energy_per_completed_task_j"]["sd"], 4),
                "Wasted_UE_Energy_Pct": round(100.0 * d["wasted_ue_energy_fraction"]["mean"], 2),
                "Violation_Rate_Pct": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                "Violation_Rate_SD": round(100.0 * d["deadline_violation_fraction"]["sd"], 2),
                "Goodput_Pct": round(100.0 * d["goodput_fraction"]["mean"], 2),
                "Offload_Ratio_Pct": round(100.0 * d["offloaded_fraction"]["mean"], 2),
            })
    df_main = pd.DataFrame(rows)
    df_main.to_csv(TAB_DIR / "table_unified_stress_10seed.csv", index=False)
    (TAB_DIR / "table_unified_stress_10seed.md").write_text(df_to_markdown(df_main), encoding="utf-8")

    # 2. Paired statistical significance table (n=10 independent seeds)
    p_rows = []
    for stress in ("Normal", "Medium", "High", "Extreme_OOD"):
        for comp_key, comp_data in stress_data["paired_comparisons"][stress].items():
            for metric, m_label, scale in (
                ("ue_energy_j", "UE Energy (J)", 1.0),
                ("ue_energy_per_completed_task_j", "J/Completed Task", 1.0),
                ("wasted_ue_energy_fraction", "Wasted Energy (%)", 100.0),
                ("deadline_violation_fraction", "Deadline Viol. (%)", 100.0),
            ):
                s = comp_data[metric]
                p_rows.append({
                    "Stress": stress.replace("_", " "),
                    "Comparison": comp_key,
                    "Metric": m_label,
                    "Mean_Diff": round(s["mean"] * scale, 4),
                    "CI95_Low": round(s["ci95"][0] * scale, 4),
                    "CI95_High": round(s["ci95"][1] * scale, 4),
                    "Rel_Change_Pct": round(s["relative_change_pct"], 2) if s["relative_change_pct"] is not None else None,
                    "t_stat": round(s["t_stat"], 3) if s["t_stat"] is not None else None,
                    "Exact_SignFlip_p": round(s["exact_signflip_p"], 6),
                    "Wilcoxon_p": round(s["wilcoxon_p"], 6) if s["wilcoxon_p"] is not None else None,
                })
    df_pair = pd.DataFrame(p_rows)
    df_pair.to_csv(TAB_DIR / "table_paired_significance_10seed.csv", index=False)
    (TAB_DIR / "table_paired_significance_10seed.md").write_text(df_to_markdown(df_pair), encoding="utf-8")

    # 3. Unified matched-task counterfactual table (all 200 episodes per condition!)
    cf_rows = []
    for stress in ("Normal", "Medium", "High", "Extreme_OOD"):
        for pol, c in stress_data["counterfactuals"][stress].items():
            cf_rows.append({
                "Stress": stress.replace("_", " "),
                "Policy": POLICY_LABELS.get(pol, pol),
                "Offloaded_Tasks": c["total_offloaded_tasks"],
                "Local_Full_J": round(c["local_full_work_energy_j"]["mean"], 4),
                "Offload_Full_J": round(c["offload_full_work_energy_j"]["mean"], 4),
                "Offload_Obs_J": round(c["offload_actual_energy_j"]["mean"], 4),
                "FullWork_Saving_Pct": round(100.0 * c["matched_full_work_saving_fraction"]["mean"], 2),
                "Observed_Saving_Pct": round(100.0 * c["matched_observed_saving_fraction"]["mean"], 2),
                "Local_Feas_Pct": round(100.0 * c["local_feasible_fraction"]["mean"], 2),
                "Offload_Succ_Pct": round(100.0 * c["offload_success_fraction"]["mean"], 2),
            })
    df_cf = pd.DataFrame(cf_rows)
    df_cf.to_csv(TAB_DIR / "table_matched_counterfactual_10seed.csv", index=False)
    (TAB_DIR / "table_matched_counterfactual_10seed.md").write_text(df_to_markdown(df_cf), encoding="utf-8")

    # 4. Dynamic smart-factory traffic trace table
    d_rows = []
    for trace_name, tdata in dyn_data["summary"].items():
        for pol in (
            "Original_QECO", "Greedy_Oracle", "Old_Selector", "Stress_QECO_Oracle",
            "Q_Shield_Oracle", "Q_Shield_Online", "Q_Shield_CoTrained_Oracle", "Q_Shield_CoTrained_Online",
        ):
            if pol not in tdata:
                continue
            d = tdata[pol]
            d_rows.append({
                "Trace": trace_name,
                "Policy": pol,
                "UE_Energy_J": round(d["ue_energy_j"]["mean"], 3),
                "J_per_Completed": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                "Wasted_Energy_Pct": round(100.0 * d["wasted_ue_energy_fraction"]["mean"], 2),
                "Violation_Rate_Pct": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                "Offload_Ratio_Pct": round(100.0 * d["offloaded_fraction"]["mean"], 2),
                "Capacity_MAE": round(d["capacity_mae"]["mean"], 3) if "capacity_mae" in d else None,
            })
    df_dyn = pd.DataFrame(d_rows)
    df_dyn.to_csv(TAB_DIR / "table_dynamic_traces_10seed.csv", index=False)
    (TAB_DIR / "table_dynamic_traces_10seed.md").write_text(df_to_markdown(df_dyn), encoding="utf-8")

    # 5. EH-QECO v3 10-seed stratified table (nominal + tight reserve)
    eh_rows = []
    for reg_key, reg_data in eh_data["regimes"].items():
        for stress in ("Normal", "Medium", "High"):
            for mode in ("NonEH_Disabled", "NonEH_Enabled", "EH_v3_Disabled", "EH_v3_Enabled", "EH_v3_QShield", "EH_v3_CoTrained_QShield"):
                if mode not in reg_data["summary"][stress]:
                    continue
                d = reg_data["summary"][stress][mode]
                eh_rows.append({
                    "Battery_Regime": reg_key,
                    "Stress": stress,
                    "Policy": mode,
                    "UE_Energy_J": round(d["ue_energy_j"]["mean"], 3),
                    "TX_Energy_J": round(d["tx_energy_j"]["mean"], 3),
                    "J_per_Completed": round(d["ue_energy_per_completed_task_j"]["mean"], 4),
                    "Violation_Rate_Pct": round(100.0 * d["deadline_violation_fraction"]["mean"], 2),
                    "Offload_Ratio_Pct": round(100.0 * d["offloaded_fraction"]["mean"], 2),
                    "Terminal_SOC_Pct": round(100.0 * d["terminal_mean_soc"]["mean"], 3),
                    "Energy_Failures": round(d["energy_failures"]["mean"], 2),
                })
    df_eh = pd.DataFrame(eh_rows)
    df_eh.to_csv(TAB_DIR / "table_eh_v3_10seed.csv", index=False)
    (TAB_DIR / "table_eh_v3_10seed.md").write_text(df_to_markdown(df_eh), encoding="utf-8")

    # 6. 72-hour duty-cycle ENO table
    eno_rows = []
    for sw_name, sw in eno_data["sweeps"].items():
        for r_on, r_off in zip(sw["harvest_enabled"], sw["harvest_disabled"]):
            eno_rows.append({
                "Scenario": sw_name,
                "Duty_Cycle_Pct": round(100.0 * r_on["duty_cycle"], 1),
                "Eff_Power_W": r_on["effective_power_w"],
                "EH_ON_Surv72h": r_on["survived_72h_zero_brownout"],
                "EH_ON_Depl_h": r_on["first_depletion_hour"],
                "EH_ON_FinalSOC_Pct": r_on["final_soc_pct"],
                "EH_OFF_Surv72h": r_off["survived_72h_zero_brownout"],
                "EH_OFF_Depl_h": r_off["first_depletion_hour"],
                "EH_OFF_FinalSOC_Pct": r_off["final_soc_pct"],
            })
    df_eno = pd.DataFrame(eno_rows)
    df_eno.to_csv(TAB_DIR / "table_eh_duty_cycle_eno.csv", index=False)
    (TAB_DIR / "table_eh_duty_cycle_eno.md").write_text(df_to_markdown(df_eno), encoding="utf-8")

    # 7. 8-Stage Ablation Ladder + R1/R3 Robustness table
    asr_path = EVID / "qshield_ablation_sensitivity_robustness.json"
    if asr_path.exists():
        asr = json.loads(asr_path.read_text(encoding="utf-8"))
        ar_rows = []
        for reg in ("Normal", "Medium", "High", "Extreme_OOD"):
            if reg not in asr["ablation_ladder"]["summary"]:
                continue
            for st in asr["ablation_ladder"]["stage_order"]:
                v = asr["ablation_ladder"]["summary"][reg][st]
                ar_rows.append({
                    "Section": f"Ablation_{reg}",
                    "Configuration": st,
                    "UE_Energy_J": round(v["ue_energy_j"]["mean"], 2),
                    "J_per_Completed": round(v["j_per_completed"]["mean"], 4),
                    "Violations_Pct": round(100.0 * v["violation_rate"]["mean"], 2),
                    "Wasted_UE_Pct": round(100.0 * v["wasted_energy_frac"]["mean"], 2),
                    "Capacity_MAE": None,
                })
        for sc in ("R1_StepDrop", "R3_AdversarialOsc"):
            for pol, v in asr["robustness"][sc].items():
                if not pol.startswith("paired_") and isinstance(v, dict) and "ue_energy_j" in v:
                    ar_rows.append({
                        "Section": sc,
                        "Configuration": pol,
                        "UE_Energy_J": round(v["ue_energy_j"]["mean"], 2),
                        "J_per_Completed": round(v["j_per_completed"]["mean"], 4),
                        "Violations_Pct": round(100.0 * v["violation_rate"]["mean"], 2),
                        "Wasted_UE_Pct": round(100.0 * v["wasted_energy_frac"]["mean"], 2),
                        "Capacity_MAE": round(v["capacity_mae"]["mean"], 3) if "capacity_mae" in v else None,
                    })
        df_ar = pd.DataFrame(ar_rows)
        df_ar.to_csv(TAB_DIR / "table_ablation_and_robustness_10seed.csv", index=False)
        (TAB_DIR / "table_ablation_and_robustness_10seed.md").write_text(df_to_markdown(df_ar), encoding="utf-8")


def build_figures(stress_data: dict, sweep_data: dict, dyn_data: dict, eh_data: dict, eno_data: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: 15-point Operating-Region Sweep ---
    sw = sweep_data["sweep"]
    caps = [r["capacity"] for r in sw]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    ax1.plot(caps, [100 * r["Original_QECO"]["matched_full_work_saving_fraction"] for r in sw],
             "s-", color="#1f77b4", label="Original QECO (Matched Saving)")
    ax1.plot(caps, [100 * r["Q_Shield_Full"]["matched_full_work_saving_fraction"] for r in sw],
             "o-", color="#d62728", label="Q-Shield (Matched Saving)")
    ax1.axhline(0, color="black", linestyle=":", linewidth=1.0)
    for d_val, c_star, col in ((0.297, 10.0673, "#2ca02c"), (0.397, 7.5315, "#9467bd")):
        ax1.axvline(c_star, color=col, linestyle="--", linewidth=1.0, label=f"Analytic $C^*({d_val})={c_star:.2f}$")
    ax1.invert_xaxis()
    ax1.set_xlabel("Effective Transmission Capacity $C_{\\mathrm{eff}}$ (capacity units)")
    ax1.set_ylabel("Matched UE-Energy Saving (%)")
    ax1.set_title("(a) Analytic vs. Empirical Energy Crossover")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=7)

    for pol, style, lbl in (
        ("Original_QECO", "s--", "Original QECO"),
        ("Greedy_Rule", "^:", "Greedy-Rule"),
        ("Stress_QECO", "d-.", "Stress-QECO (Unshielded)"),
        ("Q_Shield_Full", "o-", "Q-Shield (Zero-Retrain)"),
        ("Q_Shield_CoTrained", "P-", "Q-Shield (Co-Trained)"),
        ("Q_Shield_CoTrained_Online", "x-", "Q-Shield (Co-Trained EWMA)"),
    ):
        if pol not in sw[0]:
            continue
        ax2.plot(caps, [r[pol]["ue_energy_per_completed_task_j"] for r in sw], style, label=lbl, markersize=4)
    always_local_jpc = stress_data["summary"]["Normal"]["Always_Local"]["ue_energy_per_completed_task_j"]["mean"]
    ax2.axhline(always_local_jpc,
                color="gray", linestyle="--", linewidth=1.0, label=f"Always-Local ({always_local_jpc:.2f} J/task)")
    ax2.invert_xaxis()
    ax2.set_xlabel("Effective Transmission Capacity $C_{\\mathrm{eff}}$ (capacity units)")
    ax2.set_ylabel("UE Energy per Completed Task (J/task)")
    ax2.set_title("(b) Effective SLA-Adjusted Energy Efficiency")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=7)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_operating_region_sweep.pdf")
    fig.savefig(FIG_DIR / "fig1_operating_region_sweep.png")
    plt.close(fig)

    # --- Fig 2: Unified 10-Seed Comparison Bars ---
    regimes = ["Normal", "Medium", "High", "Extreme_OOD"]
    reg_labels = ["Normal\n(C=14.0)", "Medium\n(C=8.49)", "High\n(C=6.33)", "Extreme OOD\n(C=4.50)"]
    pols = ["Original_QECO", "Always_Local", "Greedy_Rule", "Stress_QECO", "Q_Shield_Full", "Q_Shield_Online"]
    colors = ["#4c78a8", "#9e9e9e", "#f58518", "#54a24b", "#e45756", "#b279a2"]
    x = np.arange(len(regimes))
    width = 0.13

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    panel_specs = [
        ("ue_energy_per_completed_task_j", "UE Energy / Completed Task (J)", 1.0, "(a) SLA-Adjusted Energy (J/task)"),
        ("deadline_violation_fraction", "Deadline Violation Rate (%)", 100.0, "(b) Deadline Violation Rate"),
        ("wasted_ue_energy_fraction", "Wasted UE Energy (%)", 100.0, "(c) Wasted Battery Energy on Failed Tasks"),
    ]
    for ax, (m_key, ylabel, scale, title) in zip(axes, panel_specs):
        for idx, (pol, col) in enumerate(zip(pols, colors)):
            means = [stress_data["summary"][r][pol][m_key]["mean"] * scale for r in regimes]
            errs = [(stress_data["summary"][r][pol][m_key]["ci95"][1] - stress_data["summary"][r][pol][m_key]["mean"]) * scale for r in regimes]
            ax.bar(x + (idx - 2.5) * width, means, width, yerr=errs, capsize=2, label=POLICY_LABELS[pol], color=col, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(reg_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=6.8, ncol=1)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_policy_comparison_10seed.pdf")
    fig.savefig(FIG_DIR / "fig2_policy_comparison_10seed.png")
    plt.close(fig)

    # --- Fig 3: EH-QECO v3 10-seed & 72h Duty-Cycle ENO ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))
    nom = eh_data["regimes"]["nominal_2000mAh_50soc"]["summary"]
    eh_stresses = ["Normal", "Medium", "High"]
    x_eh = np.arange(len(eh_stresses))
    w_eh = 0.24
    for idx, (m_key, lbl, col) in enumerate((
        ("NonEH_Enabled", "Non-EH Retrained", "#4c78a8"),
        ("EH_v3_Enabled", "EH-QECO v3 (Non-Degenerate)", "#54a24b"),
        ("EH_v3_QShield", "EH-QECO v3 + Q-Shield", "#e45756"),
    )):
        vals = [100.0 * nom[s][m_key]["deadline_violation_fraction"]["mean"] for s in eh_stresses]
        ax1.bar(x_eh + (idx - 1) * w_eh, vals, w_eh, label=lbl, color=col)
    ax1.set_xticks(x_eh)
    ax1.set_xticklabels(eh_stresses)
    ax1.set_ylabel("Deadline Violation Rate (%)")
    ax1.set_title("(a) EH-QECO v3 10-Seed Stratified (16 Windows, 13 Days)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=7.2)

    sw_med = eno_data["sweeps"]["DayStart_Medium_QShield_2000mAh"]
    duties = [100.0 * r["duty_cycle"] for r in sw_med["harvest_enabled"]]
    soc_on = [r["final_soc_pct"] for r in sw_med["harvest_enabled"]]
    soc_off = [r["final_soc_pct"] for r in sw_med["harvest_disabled"]]
    ax2.plot(duties, soc_on, "o-", color="#2ca02c", label="Harvest Enabled (72h Final SOC)")
    ax2.plot(duties, soc_off, "s--", color="#d62728", label="Harvest Disabled (72h Final SOC)")
    delta_star = 100.0 * eno_data["analytic_eno_duty_thresholds"]["Medium_QShield_2.318W"]
    ax2.axvline(delta_star, color="#1f77b4", linestyle=":", linewidth=1.2, label=f"Analytic ENO $\\delta^*={delta_star:.1f}\\%$")
    ax2.set_xscale("log")
    ax2.set_xlabel("Sensor Workload Duty Cycle (%) [log scale]")
    ax2.set_ylabel("72-Hour Terminal Battery SOC (%)")
    ax2.set_title("(b) 72-Hour Multi-Day Duty-Cycle ENO Threshold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_eh_v3_and_eno_duty_cycle.pdf")
    fig.savefig(FIG_DIR / "fig3_eh_v3_and_eno_duty_cycle.png")
    plt.close(fig)


def main():
    stress_data = json.loads((EVID / "unified_stress_benchmark_10seed.json").read_text(encoding="utf-8"))
    sweep_data = json.loads((EVID / "capacity_sweep_15pt.json").read_text(encoding="utf-8"))
    dyn_data = json.loads((EVID / "dynamic_traffic_trace_10seed.json").read_text(encoding="utf-8"))
    eh_data = json.loads((EVID / "eh_v3_10seed_stratified.json").read_text(encoding="utf-8"))
    eno_data = json.loads((EVID / "eh_duty_cycle_eno_72h.json").read_text(encoding="utf-8"))

    build_tables(stress_data, dyn_data, eh_data, eno_data)
    build_figures(stress_data, sweep_data, dyn_data, eh_data, eno_data)
    print(f"Generated all v2 tables under {TAB_DIR} and figures under {FIG_DIR}!")


if __name__ == "__main__":
    main()
