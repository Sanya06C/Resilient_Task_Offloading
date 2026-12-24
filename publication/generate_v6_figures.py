"""Generate v6-audited 300-DPI IEEE vector figures (PDF + PNG) with STIX math.

Preserves figures_v2..figures_v5 intact and writes to publication/figures_v6/.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EV3 = ROOT / "publication" / "evidence_v3"
EV5 = ROOT / "publication" / "evidence_v5"
EV6 = ROOT / "publication" / "evidence_v6"
FIG_DIR = ROOT / "publication" / "figures_v6"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10.6,
    "axes.titlesize": 11.4,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.6,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.9,
})

POLICY_LABELS = {
    "Nominal_QECO_Fixed": "Nominal-QECO-Fixed",
    "Always_Local": "Always-Local",
    "EDF_Crossover": "EDF-Crossover",
    "Greedy_Rule": "Greedy-Rule",
    "Greedy_Rule_WasteMin": "Greedy + Waste-Min",
    "Stress_QECO_Aligned": "Stress-QECO-Aligned",
    "CMDP_DRL": "CMDP-DRL",
    "Lyapunov_DPP": "Lyapunov-DPP",
    "Binary_SafeRL": "Binary-SafeRL",
    "Q_Shield_ZeroRetrain": "Zero-Retrain (Orig. LSTM)",
    "ZeroRetrain_On_NominalFixed": "Zero-Retrain (Nom.-Fixed)",
    "Q_Shield_CoTrained": "Q-Shield (Co-Trained)",
}


def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png")
    plt.close(fig)


def _draw_box(
    ax, x: float, y: float, w: float, h: float, title: str, body: str, *,
    fc: str = "#f0f4fa", ec: str = "#2b4c7e", title_fc: str = "#1e3a8a",
    title_fs: float = 10.2, body_fs: float = 9.2, title_pad: float = 0.024,
    body_shift: float = -0.034, linespacing: float = 1.34,
) -> None:
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2.0, y + h - title_pad, title, ha="center", va="top",
            fontsize=title_fs, fontweight="bold", color=title_fc, zorder=3)
    ax.text(x + w / 2.0, y + h / 2.0 + body_shift, body, ha="center", va="center",
            fontsize=body_fs, color="#111827", linespacing=linespacing, zorder=3)


def build_diagrams() -> None:
    # Fig 1: Clean Two-Regime Network-Stress Architecture
    fig, ax = plt.subplots(figsize=(9.6, 3.65))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _draw_box(
        ax, 0.015, 0.50, 0.46, 0.45,
        "Branch A1: Macroscopic Traffic-Proxy Stress",
        "Smart-factory flow captures ($\\mathrm{a\\_day1},\\,\\mathrm{s\\_day1}$)\n"
        "Mapping: $C_{\\mathrm{eff}}(M)=C_{\\mathrm{nom}}\\max(M^{-\\alpha},\\,0.25)$\n"
        "Static tiers (14.0–4.5), bursts, R1–R3 & $\\alpha\\in\\{1/3,0.50,2/3,1.0\\}$",
        fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=10.6, body_fs=9.3,
        title_pad=0.030, body_shift=-0.042, linespacing=1.40,
    )
    _draw_box(
        ax, 0.525, 0.50, 0.46, 0.45,
        "Branch A2: 5.2 GHz Wireless PHY/MAC",
        "Log-distance PL + AR(1) Rician/Rayleigh fading\n"
        "7-tier MCS (0–16 Mbps) + bounded ARQ ($N_{\\mathrm{ARQ}}=3$)\n"
        "External interference ($-100$ to $-73$ dBm) & beacon drops",
        fc="#f0fdf4", ec="#15803d", title_fc="#14532d", title_fs=10.6, body_fs=9.3,
        title_pad=0.030, body_shift=-0.042, linespacing=1.40,
    )
    _draw_box(
        ax, 0.05, 0.04, 0.90, 0.35,
        "Shared Discrete-Slot IIoT-MEC Core, Structural Mismatch & Power Ledger",
        "$N_{\\mathrm{UE}}$ UEs, $N_{\\mathrm{edge}}$ servers, slot $\\Delta t=0.1$ s, deadline $D_{\\max}$, FIFO / SJF / LJF queues\n"
        "Metrics: $\\bar{E}_{\\mathrm{comp}}$ (J/task), $\\bar{E}_{\\mathrm{arr}}$ (J/task), Deadline Violations ($V_{\\mathrm{viol}}$), Waste ($W_{\\mathrm{waste}}$)\n"
        "Audits: Param. & structural mismatch ($\\pm 30\\%$ dens., SJF/LJF, stale queues), scale & host CPU",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=10.4, body_fs=9.1,
        title_pad=0.028, body_shift=-0.040, linespacing=1.38,
    )
    for x0, y0, x1, y1 in ((0.25, 0.488, 0.33, 0.402), (0.75, 0.488, 0.67, 0.402)):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="<->", lw=1.8, color="#374151"))
    _save_fig(fig, "fig1_system_architecture_v6")

    # Fig 2: Unified Two-Stage Q-Shield Architecture
    fig, ax = plt.subplots(figsize=(9.8, 4.65))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _draw_box(
        ax, 0.015, 0.51, 0.45, 0.45,
        "Stage 1: Optional Masked Co-Training",
        "Dueling MLP: $9{\\rightarrow}64{\\rightarrow}64{\\rightarrow}(V{:}1,\\,A{:}3)$ (5,060 params)\n"
        "Curriculum: $C\\in[5.5,\\,14.5]$ + live EWMA + jitter\n"
        "Masked Double-DQN: $\\mathrm{argmax}_{a'\\in\\mathcal{F}}\\,Q_\\theta(s_{t+1}, a')$\n"
        "Reward: $-E_{\\mathrm{UE}}-E_{\\mathrm{waste}}-3.5\\,\\mathbb{I}[\\mathrm{viol}]-0.03\\,D_{\\mathrm{tot}}$",
        fc="#eff6ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=10.4, body_fs=9.0,
        title_pad=0.028, body_shift=-0.038, linespacing=1.42,
    )
    _draw_box(
        ax, 0.015, 0.03, 0.45, 0.38,
        "Zero-Retrain Mode (Frozen Wrapper)",
        "Wraps Nominal-QECO-Fixed MLP or Orig. LSTM\n"
        "Trust decay: $\\min(1,\\,\\hat{C}/C_{\\mathrm{nom}})^2$, $\\gamma_0=0.06$\n"
        "$-9.6\\%$ Med energy without policy retraining",
        fc="#f3f4f6", ec="#4b5563", title_fc="#111827", title_fs=10.4, body_fs=9.0,
        title_pad=0.028, body_shift=-0.038, linespacing=1.40,
    )
    _draw_box(
        ax, 0.515, 0.38, 0.47, 0.58,
        "Stage 2: Non-Anticipative Shield (Core Screening + Fallback)",
        "1. FIFO lookahead over $a\\in\\{0,\\dots,N_{\\mathrm{edge}}\\}$ (0.076 ms E2E CPU)\n"
        "2. Feasible ($\\mathcal{F}\\neq\\emptyset$): trust-gated $Q$-score\n"
        "   $\\hat{E}(a) + \\lambda_{\\mathrm{bal}}\\hat{u}_e(a) - \\gamma_Q\\tilde{A}_Q(s_t, a)$\n"
        "3. Infeasible ($\\mathcal{F}=\\emptyset$): waste-min fallback ($p_{\\mathrm{ret}}$)\n"
        "   $\\mathrm{argmin}_a\\,[\\hat{E}_{\\mathrm{waste}}(a) + \\eta_{\\mathrm{blk}}\\hat{B}(a)]$",
        fc="#f0fdf4", ec="#15803d", title_fc="#14532d", title_fs=10.3, body_fs=9.0,
        title_pad=0.030, body_shift=-0.040, linespacing=1.44,
    )
    _draw_box(
        ax, 0.515, 0.03, 0.47, 0.27,
        "Online EWMA + 100 ms AP Beacon",
        "Active TX: asymmetric EWMA ($\\alpha_{\\downarrow}=0.50,\\,\\alpha_{\\uparrow}=0.25$)\n"
        "Innovation $\\bar{\\iota}_{t,u}$; idle UEs blend 15% beacon",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=10.3, body_fs=9.1,
        title_pad=0.024, body_shift=-0.034, linespacing=1.38,
    )
    ax.annotate("", xy=(0.503, 0.72), xytext=(0.477, 0.72), arrowprops=dict(arrowstyle="->", lw=1.8, color="#1d4ed8"))
    ax.annotate("", xy=(0.503, 0.57), xytext=(0.477, 0.24), arrowprops=dict(arrowstyle="->", lw=1.8, linestyle="--", color="#374151"))
    ax.annotate("", xy=(0.75, 0.368), xytext=(0.75, 0.312), arrowprops=dict(arrowstyle="<->", lw=1.8, color="#b45309"))
    _save_fig(fig, "fig2_qshield_architecture_v6")

    # Fig 3: Decision Flowchart
    fig, ax = plt.subplots(figsize=(10.2, 5.75))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    rect_top = mpatches.FancyBboxPatch((0.03, 0.875), 0.94, 0.095, boxstyle="round,pad=0.010,rounding_size=0.016",
                                       facecolor="#eff6ff", edgecolor="#1d4ed8", linewidth=1.45, zorder=2)
    ax.add_patch(rect_top)
    ax.text(0.50, 0.922, "Task Arrival at UE $u$: $(s, d, D_{\\max})$, Queues, Capacity $\\hat{C}_{t,u}$ & Innovation $\\bar{\\iota}_{t,u}$",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1e3a8a", zorder=3)
    _draw_box(
        ax, 0.03, 0.655, 0.43, 0.160,
        "1. Query Backbone (DRL or Heuristic)",
        "Co-Trained D3QN, Nom.-Fixed / Orig. QECO, or Rule\n"
        "Compute $Q(s_t, a)$ (if any) & $a_{\\mathrm{nom}}$",
        fc="#eff6ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=10.3, body_fs=9.1, title_pad=0.022, body_shift=-0.032, linespacing=1.36,
    )
    _draw_box(
        ax, 0.54, 0.655, 0.43, 0.160,
        "2. Non-Anticipative FIFO Lookahead",
        "Simulate Local ($a=0$) & Edges ($a\\geq 1$)\n"
        "Predict $(D_{\\mathrm{pred}},\\,\\hat{E},\\,\\hat{u}_e,\\,\\hat{E}_{\\mathrm{waste}},\\,\\hat{B})$",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=10.3, body_fs=9.3, title_pad=0.022, body_shift=-0.032, linespacing=1.36,
    )
    cx, cy, dx, dy = 0.50, 0.485, 0.165, 0.078
    diamond = mpatches.Polygon([[cx, cy + dy], [cx + dx, cy], [cx, cy - dy], [cx - dx, cy]],
                               closed=True, facecolor="#fef3c7", edgecolor="#b45309", linewidth=1.6, zorder=3)
    ax.add_patch(diamond)
    ax.text(cx, cy, "Feasible Set\n$\\mathcal{F}(s_t)\\neq\\emptyset$ ?", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#78350f", linespacing=1.22, zorder=4)
    _draw_box(
        ax, 0.03, 0.135, 0.43, 0.225,
        "3a. Trust-Gated Feasible Scoring",
        "Trust gate: $\\gamma_Q = \\gamma_{\\mathrm{base}}\\,g_{\\mathrm{cap}}(\\hat{C}_u)\\,g_{\\mathrm{inn}}(\\bar{\\iota}_u)$\n"
        "Normalize $\\tilde{A}_Q\\in[0,1]$ over $\\mathcal{F}(s_t)$\n"
        "$a^* = \\mathrm{argmin}_{a\\in\\mathcal{F}}\\,(\\hat{E} + \\lambda_{\\mathrm{bal}}\\hat{u}_e - \\gamma_Q\\tilde{A}_Q)$",
        fc="#f0fdf4", ec="#15803d", title_fc="#14532d", title_fs=10.3, body_fs=9.0, title_pad=0.022, body_shift=-0.034, linespacing=1.42,
    )
    _draw_box(
        ax, 0.54, 0.135, 0.43, 0.225,
        "3b. Waste-Minimization Fallback",
        "All candidate routes miss deadline $D_{\\max}$\n"
        "Avoid burning RF power on doomed $a_{\\mathrm{nom}}$ ($p_{\\mathrm{ret}}$)\n"
        "$a^*_{\\mathrm{infeas}} = \\mathrm{argmin}_a\\,[\\hat{E}_{\\mathrm{waste}}(a) + \\eta_{\\mathrm{blk}}\\hat{B}(a)]$",
        fc="#fef2f2", ec="#b91c1c", title_fc="#7f1d1d", title_fs=10.3, body_fs=9.0, title_pad=0.022, body_shift=-0.034, linespacing=1.42,
    )
    rect_bot = mpatches.FancyBboxPatch((0.03, 0.02), 0.94, 0.068, boxstyle="round,pad=0.010,rounding_size=0.016",
                                       facecolor="#f5f3ff", edgecolor="#6d28d9", linewidth=1.45, zorder=2)
    ax.add_patch(rect_bot)
    ax.text(0.50, 0.054, "Execute $a_u^*(t)$ $\\rightarrow$ Update Asymmetric EWMA ($\\hat{C}_{t,u},\\,\\bar{\\iota}_{t,u}$) & Masked Replay Buffer",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#4c1d95", zorder=3)
    ax.annotate("", xy=(0.245, 0.827), xytext=(0.40, 0.865), arrowprops=dict(arrowstyle="->", lw=1.6, color="#374151"))
    ax.annotate("", xy=(0.755, 0.827), xytext=(0.60, 0.865), arrowprops=dict(arrowstyle="->", lw=1.6, color="#374151"))
    ax.annotate("", xy=(0.415, 0.550), xytext=(0.245, 0.643), arrowprops=dict(arrowstyle="->", lw=1.6, color="#374151"))
    ax.annotate("", xy=(0.585, 0.550), xytext=(0.755, 0.643), arrowprops=dict(arrowstyle="->", lw=1.6, color="#374151"))
    ax.annotate("", xy=(0.245, 0.372), xytext=(cx - dx, cy), arrowprops=dict(arrowstyle="->", lw=1.7, color="#15803d"))
    ax.annotate("", xy=(0.755, 0.372), xytext=(cx + dx, cy), arrowprops=dict(arrowstyle="->", lw=1.7, color="#b91c1c"))
    ax.text(0.24, 0.460, "Yes ($\\mathcal{F}\\neq\\emptyset$)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#15803d")
    ax.text(0.76, 0.460, "No ($\\mathcal{F}=\\emptyset$)", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#b91c1c")
    ax.annotate("", xy=(0.35, 0.098), xytext=(0.245, 0.123), arrowprops=dict(arrowstyle="->", lw=1.6, color="#374151"))
    ax.annotate("", xy=(0.65, 0.098), xytext=(0.755, 0.123), arrowprops=dict(arrowstyle="->", lw=1.6, color="#374151"))
    _save_fig(fig, "fig3_qshield_flowchart_v6")


def build_data_figures(ev: dict) -> None:
    sweep, asr = ev["sweep"], ev["asr"]
    st25, par25, aux10 = ev["st25"], ev["par25"], ev["aux10"]
    dyn10 = aux10["dynamic_summary"]
    phy10 = aux10["phy_mac_summary"]
    mm10 = aux10["mismatch_summary"]
    sc10 = aux10["scale_workload_summary"]
    pwr10 = aux10["power_summary"]
    alp10 = aux10["alpha_sweep_summary"]

    # Fig 4: EWMA Workflow & Empirical R1 Tracking
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.95))
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1); ax1.axis("off")
    _draw_box(
        ax1, 0.015, 0.55, 0.97, 0.41,
        "Active TX: Non-Anticipative Observation",
        "Realized rate: $r_{t,u} = \\mathrm{clip}(v_{t,u}/(f_{t,u}\\Delta t),\\,1,\\,28)$\n"
        "Asymmetric EWMA: $\\alpha_{\\downarrow}=0.50$, $\\alpha_{\\uparrow}=0.25$\n"
        "Innovation $\\bar{\\iota}_{t,u}$ tracks $|r_{t,u}-\\hat{C}_{t-1,u}|/\\hat{C}_{t-1,u}$",
        fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=10.3, body_fs=9.1, title_pad=0.026, body_shift=-0.036, linespacing=1.38,
    )
    _draw_box(
        ax1, 0.015, 0.04, 0.97, 0.41,
        "Idle UEs: 100 ms AP Beacon Sync",
        "AP broadcasts cell mean $(\\bar{C}_t,\\,\\bar{\\iota}_{\\mathrm{cell}})$ (160–320 bps)\n"
        "Idle UEs blend 15%: $\\hat{C} \\leftarrow 0.85\\,\\hat{C} + 0.15\\,\\bar{C}_t$\n"
        "Tolerant to $\\leq 50$% drops; 100% blackout stalls idle recovery",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=10.3, body_fs=8.9, title_pad=0.026, body_shift=-0.036, linespacing=1.38,
    )
    ax1.annotate("", xy=(0.50, 0.462), xytext=(0.50, 0.538), arrowprops=dict(arrowstyle="<->", lw=1.6, color="#374151"))
    ax1.set_title("(a) Asymmetric EWMA & Beacon Sync", pad=6)

    trk = dyn10["R1_StepDrop"]["Q_Shield_CoTrained_EWMA"]["r1_trajectory"]
    slots = np.arange(len(trk["true"]))
    c_true, c_est, c_sd, inn = np.array(trk["true"]), np.array(trk["est_mean"]), np.array(trk["est_sd"]), np.array(trk["inn_mean"])
    ax2.plot(slots, c_true, "k--", lw=1.6, label="True $C_{\\mathrm{eff}}(t)$")
    ax2.plot(slots, c_est, "-", color="#1d4ed8", lw=1.8, label="EWMA $\\hat{C}(t)$")
    ax2.fill_between(slots, c_est - c_sd, c_est + c_sd, color="#1d4ed8", alpha=0.18, label="$\\pm 1$ Seed SD")
    ax2.set_xlabel("Slot Index $t$ ($\\Delta t = 0.1$ s)"); ax2.set_ylabel("Capacity (units/s)", color="#1d4ed8")
    ax2.set_ylim(4.8, 17.6); ax2.set_title("(b) R1 Step-Drop Tracking (10 Fresh Seeds)", pad=6); ax2.grid(True, linestyle="--", alpha=0.28)
    ax2_r = ax2.twinx()
    ax2_r.plot(slots, inn, ":", color="#dc2626", lw=1.7, label="Innovation $\\bar{\\iota}(t)$")
    ax2_r.set_ylabel("Innovation $\\bar{\\iota}(t)$", color="#dc2626"); ax2_r.set_ylim(-0.02, 0.72)
    l1, lb1 = ax2.get_legend_handles_labels(); l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d1d5db")
    plt.tight_layout()
    _save_fig(fig, "fig4_online_ewma_workflow_v6")

    # Fig 5: 15-Point Operating Region Sweep
    sw = sweep["sweep"]
    caps = [r["capacity"] for r in sw]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.05))
    ax1.plot(caps, [100.0 * r["Original_QECO"]["matched_full_work_saving_fraction"]["mean"] for r in sw], "s--", color="#6b7280", markersize=4.0, lw=1.35, label="Orig. QECO (Legacy)")
    ax1.plot(caps, [100.0 * r["Q_Shield_ZeroRetrain"]["matched_full_work_saving_fraction"]["mean"] for r in sw], "o-", color="#dc2626", markersize=4.4, lw=1.65, label="Zero-Retr. (Orig.)")
    ax1.plot(caps, [100.0 * r["Q_Shield_CoTrained"]["matched_full_work_saving_fraction"]["mean"] for r in sw], "P-", color="#15803d", markersize=4.8, lw=1.65, label="Co-Trained")
    ax1.axhline(0.0, color="#111827", linestyle=":", lw=1.0)
    for d_val, c_star, col in ((0.297, 10.0673, "#15803d"), (0.397, 7.5315, "#7e22ce")):
        ax1.axvline(c_star, color=col, linestyle="--", lw=1.2, label=f"$C_x^*({d_val})={c_star:.2f}$")
    ax1.invert_xaxis()
    ax1.set_xlabel("Capacity $C_{\\mathrm{eff}}$ (units/s)"); ax1.set_ylabel("Matched Energy Saving (%)")
    ax1.set_title("(a) Analytic vs. Empirical Crossover"); ax1.grid(True, linestyle="--", alpha=0.28)
    ax1.legend(loc="lower left", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95)

    for pol, style, col, lbl, lw_v in (
        ("Original_QECO", "s:", "#9ca3af", "Orig. QECO (Leg.)", 1.25),
        ("Nominal_QECO_Fixed", "v-", "#0891b2", "Nom.-QECO-Fixed", 1.85),
        ("Greedy_Rule", "^:", "#f58518", "Greedy-Rule", 1.45),
        ("CMDP_DRL", "d-.", "#9333ea", "CMDP-DRL", 1.35),
        ("Lyapunov_DPP", "*-.", "#db2777", "Lyap.-DPP", 1.35),
        ("Stress_QECO_Aligned", "h:", "#16a34a", "Stress-Al.", 1.45),
        ("Q_Shield_ZeroRetrain", "o-", "#dc2626", "Zero-Retr. (Orig.)", 1.65),
        ("Q_Shield_CoTrained", "P-", "#111827", "Co-Trained", 1.75),
    ):
        ax2.plot(caps, [r[pol]["ue_energy_per_completed_task_j"]["mean"] for r in sw], style, color=col, label=lbl, markersize=4.0, lw=lw_v)
    al_j = ev["stress"]["summary"]["Normal"]["Always_Local"]["ue_energy_per_completed_task_j"]["mean"]
    ax2.axhline(al_j, color="#4b5563", linestyle="--", lw=1.25, label=f"Always-Local ({al_j:.2f} J/task; 52.6% viol.)")
    for d_val, c_star, col in ((0.297, 10.0673, "#15803d"), (0.397, 7.5315, "#7e22ce")):
        ax2.axvline(c_star, color=col, linestyle="--", lw=1.1, alpha=0.82)
        ax2.text(c_star - 0.15, 0.67, f"$C_x^*({d_val})$", color=col, fontsize=8.4, fontweight="bold", ha="left", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    ax2.invert_xaxis(); ax2.set_ylim(0.62, 2.38)
    ax2.set_xlabel("Capacity $C_{\\mathrm{eff}}$ (units/s)"); ax2.set_ylabel("Energy / Completed Task (J/task)")
    ax2.set_title("(b) SLA-Adjusted Efficiency vs. Primary Baseline"); ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout()
    _save_fig(fig, "fig5_operating_region_sweep_v6")

    # Fig 6: Fresh 25-Seed Static Comparison INCLUDING Greedy+Waste-Min & Zero-Retrain (Nom.-Fixed)!
    regimes = ["Normal", "Medium", "High", "Extreme_OOD"]
    reg_labels = ["Normal\n(14.0)", "Medium\n(8.49)", "High\n(6.33)", "Ext.-OOD\n(4.50)"]
    pols = [
        "Nominal_QECO_Fixed", "Always_Local", "EDF_Crossover", "Greedy_Rule", "Greedy_Rule_WasteMin",
        "Stress_QECO_Aligned", "CMDP_DRL", "Lyapunov_DPP", "Binary_SafeRL",
        "ZeroRetrain_On_NominalFixed", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained",
    ]
    cols = ["#0891b2", "#9ca3af", "#a16207", "#f58518", "#d97706", "#54a24b", "#9333ea", "#ec4899", "#9c755f", "#ef4444", "#991b1b", "#111827"]
    x = np.arange(len(regimes)); width = 0.068
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.25))
    specs = [
        ("ue_energy_per_completed_task_j", "UE Energy / Completed (J/task)", 1.0, "(a) SLA-Adjusted Energy ($n=25$)"),
        ("deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) Deadline Violation Rate ($n=25$)"),
        ("ue_energy_per_arrived_task_j", "UE Energy / Arrived Task (J/task)", 1.0, "(c) Energy per Arrived Task ($n=25$)"),
    ]
    for ax, (mk, yl, sc_val, tit) in zip(axes, specs):
        for idx, (pol, col) in enumerate(zip(pols, cols)):
            src = st25["summary"]
            means = [src[r][pol][mk]["mean"] * sc_val for r in regimes]
            errs = [(src[r][pol][mk]["ci95"][1] - src[r][pol][mk]["mean"]) * sc_val for r in regimes]
            ax.bar(x + (idx - 5.5) * width, means, width, yerr=errs, capsize=1.1, error_kw={"elinewidth": 0.68},
                   label=POLICY_LABELS.get(pol, pol), color=col, alpha=0.93)
        ax.set_xticks(x); ax.set_xticklabels(reg_labels); ax.set_ylabel(yl); ax.set_title(tit); ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    axes[0].set_ylim(0, 1.85); axes[1].set_ylim(0, 58); axes[2].set_ylim(0, 1.25)
    h6, l6 = axes[0].get_legend_handles_labels()
    fig.legend(h6, l6, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=4, fontsize=8.7, frameon=True, facecolor="white", edgecolor="#d1d5db")
    plt.tight_layout(rect=[0, 0, 1, 0.85])
    _save_fig(fig, "fig6_static_baselines_25seed_v6")

    # Fig 8: Ablation, OOD Gate, Noise, & Mismatch INCLUDING Adversarial LJF & Greedy+WM!
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10.5, 7.0))
    cl_stgs = [
        ("S0", "Stress_QECO_Aligned", "S0\nStress-Al."),
        ("S1", "Abl_Feas_Only", "S1\n+Feas"),
        ("S2/S3", "Abl_Waste_Fallback", "S2/S3\n+Waste-Min"),
        ("S4", "Q_Shield_CoTrained", "S4\n+Co-Tr."),
        ("S5", "Q_Shield_CoTrained_EWMA", "S5\n+EWMA"),
    ]
    xa = np.arange(len(cl_stgs))
    med_m = [100 * st25["summary"]["Medium"][pk]["deadline_violation_fraction"]["mean"] for _, pk, _ in cl_stgs]
    med_e = [100 * (st25["summary"]["Medium"][pk]["deadline_violation_fraction"]["ci95"][1] - st25["summary"]["Medium"][pk]["deadline_violation_fraction"]["mean"]) for _, pk, _ in cl_stgs]
    hi_m = [100 * st25["summary"]["High"][pk]["deadline_violation_fraction"]["mean"] for _, pk, _ in cl_stgs]
    hi_e = [100 * (st25["summary"]["High"][pk]["deadline_violation_fraction"]["ci95"][1] - st25["summary"]["High"][pk]["deadline_violation_fraction"]["mean"]) for _, pk, _ in cl_stgs]
    ax1.bar(xa - 0.19, med_m, 0.36, yerr=med_e, capsize=2.0, label="Medium ($C=8.49$)", color="#3b82f6")
    ax1.bar(xa + 0.19, hi_m, 0.36, yerr=hi_e, capsize=2.0, label="High ($C=6.33$)", color="#dc2626")
    ax1.set_xticks(xa); ax1.set_xticklabels([l for _, _, l in cl_stgs], fontsize=8.8); ax1.set_ylim(0, 27.5)
    ax1.set_ylabel("Deadline Violation Rate (%)"); ax1.set_title("(a) Clean Stress-Aligned Ablation ($n=25$)"); ax1.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

    g_on = asr["hyperparameter_sensitivity"]["gamma_in_cotrained_envelope"]["Extreme_OOD"]
    g_off = asr["hyperparameter_sensitivity"]["gamma_in_cotrained_ungated"]["Extreme_OOD"]
    ax2.plot([x["param"] for x in g_on], [x["j_per_completed"]["mean"] for x in g_on], "o-", color="#15803d", lw=1.7, label="Envelope Gate ON")
    ax2.plot([x["param"] for x in g_off], [x["j_per_completed"]["mean"] for x in g_off], "s--", color="#dc2626", lw=1.7, label="Envelope Gate OFF")
    ax2.axvline(0.38, color="#6b7280", linestyle=":", lw=1.1, label="Default $\\gamma_{\\mathrm{in}}=0.38$")
    ax2.set_xlabel("In-Distribution Q-Weight $\\gamma_{\\mathrm{in}}$"); ax2.set_ylabel("OOD Energy/Task ($C=4.5$)")
    ax2.set_ylim(1.179, 1.201); ax2.set_title("(b) Envelope Gate OOD Safeguard"); ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white")

    for pol, st_fmt, lbl, col in (
        ("Q_Shield_CoTrained_Noisy", "o-", "Q-Shield (Co-Trained)", "#111827"),
        ("Q_Shield_Noisy", "s-", "Zero-Retrain (Orig.)", "#dc2626"),
        ("Greedy_Noisy", "^:", "Greedy-Rule", "#f58518"),
        ("Stress_QECO_Aligned_Noisy", "d--", "Stress-QECO-Aligned", "#15803d"),
    ):
        items = asr["robustness_sweeps"]["R2_NoisyCap"]["Medium"][pol]
        ax3.plot([100 * it["sigma"] for it in items], [100 * it["violation_rate"]["mean"] for it in items], st_fmt, color=col, lw=1.7, label=lbl)
    ax3.set_xlabel("Capacity Estimation Noise Std. Dev. $\\sigma$ (%)"); ax3.set_ylabel("Medium Violations (%)")
    ax3.set_ylim(9.6, 17.0); ax3.set_title("(c) R2 Noise Robustness (10 Seeds)"); ax3.grid(True, linestyle="--", alpha=0.28)
    ax3.legend(loc="lower right", fontsize=8.6, frameon=True, facecolor="white", framealpha=0.95)

    mm_bars = [
        ("param_nominal", "Nom.\nFIFO"),
        ("struct_density_jitter_30", "$\\pm 30\\%$\nDens."),
        ("struct_nonfifo_sjf_edge_jitter", "SJF+\nEdgeJit."),
        ("struct_nonfifo_ljf_edge_jitter", "Adv. LJF\n+EdgeJit."),
        ("stale_3slots_audit", "Stale\n3-slot"),
    ]
    xm = np.arange(len(mm_bars)); wm = 0.20
    for idx, (pol, lbl, col) in enumerate((
        ("Greedy_Rule_WasteMin", "Greedy+Waste-Min", "#d97706"),
        ("ZeroRetrain_On_NominalFixed", "Zero-Retr. (Nom.)", "#dc2626"),
        ("Binary_SafeRL", "Binary-SafeRL", "#9c755f"),
        ("Q_Shield_CoTrained", "Co-Trained", "#111827"),
    )):
        vals, errs = [], []
        for md, _ in mm_bars:
            b = mm10[md]["High"][pol]["deadline_violation_fraction"]
            vals.append(100.0 * b["mean"])
            errs.append(100.0 * (b["ci95"][1] - b["mean"]))
        ax4.bar(xm + (idx - 1.5) * wm, vals, wm, yerr=errs, capsize=1.5, error_kw={"elinewidth": 0.75}, label=lbl, color=col, alpha=0.93)
    ax4.set_xticks(xm); ax4.set_xticklabels([x[1] for x in mm_bars], fontsize=8.4)
    ax4.set_ylabel("High Violations (%)"); ax4.set_ylim(0, 44.5)
    ax4.set_title("(d) Structural (SJF & Adv. LJF) & Stale Mismatch (High, $n=10$)"); ax4.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax4.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout()
    _save_fig(fig, "fig7_ablation_sens_robust_v6")

    # Fig 7: Backbone-Agnostic Fallback & Matched-Backbone Pareto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.7, 4.2))
    fb_groups = [
        ("EDF\n(Med)", "Medium", "EDF_Crossover", "EDF_Crossover_WasteMin"),
        ("EDF\n(High)", "High", "EDF_Crossover", "EDF_Crossover_WasteMin"),
        ("Greedy\n(Med)", "Medium", "Greedy_Rule", "Greedy_Rule_WasteMin"),
        ("Stress-Al.\n(Med)", "Medium", "Stress_QECO_Aligned", "Abl_Waste_Fallback"),
        ("Nom.-Fixed\n(Med)", "Medium", "Nominal_QECO_Fixed", "ZeroRetrain_On_NominalFixed"),
    ]
    xf = np.arange(len(fb_groups)); wf = 0.34
    base_e = [st25["summary"][st][b]["ue_energy_per_completed_task_j"]["mean"] for _, st, b, _ in fb_groups]
    fb_e = [st25["summary"][st][f]["ue_energy_per_completed_task_j"]["mean"] for _, st, _, f in fb_groups]
    ax1.bar(xf - wf / 2, base_e, wf, label="Backbone Without Stage 2 Screen/Fallback", color="#9ca3af", edgecolor="#374151")
    ax1.bar(xf + wf / 2, fb_e, wf, label="Backbone + Q-Shield Screen/Fallback", color="#15803d", edgecolor="#14532d")
    for i, (be_v, fe_v) in enumerate(zip(base_e, fb_e)):
        ax1.annotate(f"{((fe_v - be_v)/be_v)*100:+.1f}%", xy=(i + wf / 2 + 0.03, fe_v + 0.022), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#14532d")
    ax1.set_xticks(xf); ax1.set_xticklabels([g[0] for g in fb_groups], fontsize=8.8)
    ax1.set_ylim(0, 1.68); ax1.set_ylabel("UE Energy / Completed Task (J/task)")
    ax1.set_title("(a) Backbone-Agnostic Screen/Fallback ($n=25$)"); ax1.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    ann_pos = {
        "Extreme_OOD": ((-2.2, -0.008, "right"), (-0.4, -0.028, "center")),
        "High": ((1.1, 0.002, "left"), (1.2, 0.011, "left")),
    }
    for tier_k, col, lbl in (
        ("Extreme_OOD", "#dc2626", "Ext.-OOD Co-Tr. $p_{\\mathrm{ret}}\\in[0,1]$"),
        ("High", "#2563eb", "High Co-Tr. $p_{\\mathrm{ret}}\\in[0,1]$"),
    ):
        pts = sorted(par25["summary"][tier_k]["CoTr_QShield"].items(), key=lambda kv: float(kv[0]))
        vs = [100.0 * v["deadline_violation_fraction"]["mean"] for _, v in pts]
        es = [v["ue_energy_per_completed_task_j"]["mean"] for _, v in pts]
        ax2.plot(vs, es, "o-", color=col, lw=1.8, markersize=5.2, label=lbl)
        (dx0, dy0, ha0), (dx1, dy1, ha1) = ann_pos[tier_k]
        ax2.annotate(
            "Q-Shield\n($p_{\\mathrm{ret}}=0$)", xy=(vs[0], es[0]), xytext=(vs[0] + dx0, es[0] + dy0),
            fontsize=7.4, color=col, fontweight="bold", ha=ha0, va="center",
            arrowprops=dict(arrowstyle="->", lw=0.8, color=col, alpha=0.8),
        )
        ax2.annotate(
            "Retention\n($p_{\\mathrm{ret}}=1$)", xy=(vs[-1], es[-1]), xytext=(vs[-1] + dx1, es[-1] + dy1),
            fontsize=7.4, color=col, ha=ha1, va="center",
            arrowprops=dict(arrowstyle="->", lw=0.8, color=col, alpha=0.8),
        )
        pts_s = sorted(par25["summary"][tier_k]["StressAl_QShield"].items(), key=lambda kv: float(kv[0]))
        ax2.plot([100.0 * v["deadline_violation_fraction"]["mean"] for _, v in pts_s],
                 [v["ue_energy_per_completed_task_j"]["mean"] for _, v in pts_s],
                 "--", color=col, alpha=0.55, lw=1.3, label="Stress-Al. Q-Sh. $p_{\\mathrm{ret}}$" if tier_k == "Extreme_OOD" else None)

    for st_k, mk, lbl_b, col_b, var_b in (
        ("Extreme_OOD", "D", "Binary-SafeRL (Stress-Al.)", "#111827", "StressAl_BinarySafeRL"),
        ("High", "D", None, "#111827", "StressAl_BinarySafeRL"),
        ("Extreme_OOD", "*", "Binary-SafeRL (Co-Tr. Backb.)", "#7c3aed", "CoTr_BinarySafeRL"),
        ("High", "*", None, "#7c3aed", "CoTr_BinarySafeRL"),
    ):
        d_b = par25["summary"][st_k][var_b]["1.00"]
        ax2.scatter([100.0 * d_b["deadline_violation_fraction"]["mean"]],
                    [d_b["ue_energy_per_completed_task_j"]["mean"]],
                    marker=mk, s=55 if mk == "D" else 90, color=col_b, zorder=5, label=lbl_b)
    ax2.set_xlim(17.5, 36.2); ax2.set_ylim(1.092, 1.300)
    ax2.set_xlabel("Deadline Violation Rate (%)"); ax2.set_ylabel("UE Energy / Completed Task (J/task)")
    ax2.set_title("(b) Matched-Backbone Pareto ($n=25$ Fresh Seeds)"); ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white")
    plt.tight_layout()
    _save_fig(fig, "fig7b_fallback_pareto_v6")

    # Fig 9: Dynamic Traces Including Greedy+Waste-Min & Zero-Retr. (Nom.-Fixed)!
    scs = ["a_day1_validation_burst", "s_day1_validation_burst", "R1_StepDrop", "R3_AdversarialOsc"]
    sc_lbls = ["a_day1 Burst", "s_day1 Burst", "R1 Step-Drop", "R3 Adv. Osc."]
    d_pols = [
        ("Nominal_QECO_Fixed", "Nom.-QECO-Fixed", "#0891b2"),
        ("EDF_Crossover", "EDF-Crossover", "#a16207"),
        ("Greedy_WasteMin_Oracle", "Greedy+WM (Or.)", "#d97706"),
        ("Stress_QECO_Aligned_Oracle", "Stress-Al.", "#54a24b"),
        ("CMDP_DRL_Oracle", "CMDP-DRL", "#9333ea"),
        ("Lyapunov_DPP_Oracle", "Lyap.-DPP", "#ec4899"),
        ("Binary_SafeRL_Oracle", "Binary-SafeRL", "#9c755f"),
        ("ZeroRetrain_NomFixed_Oracle", "Zero-R. Nom. (Or.)", "#dc2626"),
        ("Q_Shield_CoTrained_Oracle", "Co-Tr. (Or.)", "#111827"),
        ("Q_Shield_CoTrained_EWMA", "Co-Tr. (EWMA)", "#16a34a"),
    ]
    xd = np.arange(len(scs)); wd = 0.082
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.15))
    for ax, mk, yl, sc_val, tit in (
        (ax1, "ue_energy_per_completed_task_j", "UE Energy / Completed (J/task)", 1.0, "(a) Dynamic Traces: Energy ($n=10$ Fresh Seeds)"),
        (ax2, "deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) Dynamic Traces: Violations ($n=10$ Fresh Seeds)"),
    ):
        for idx, (pol, lbl, col) in enumerate(d_pols):
            means = [dyn10[s][pol][mk]["mean"] * sc_val for s in scs]
            errs = [(dyn10[s][pol][mk]["ci95"][1] - dyn10[s][pol][mk]["mean"]) * sc_val for s in scs]
            ax.bar(xd + (idx - 4.5) * wd, means, wd, yerr=errs, capsize=1.3, error_kw={"elinewidth": 0.72}, label=lbl, color=col, alpha=0.93)
        ax.set_xticks(xd); ax.set_xticklabels(sc_lbls); ax.set_ylabel(yl); ax.set_title(tit); ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.set_ylim(0, 1.25); ax2.set_ylim(0, 31.0)
    h8, l8 = ax1.get_legend_handles_labels()
    fig.legend(h8, l8, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=5, fontsize=8.8, frameon=True, facecolor="white", edgecolor="#d1d5db")
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    _save_fig(fig, "fig8_dynamic_traces_10seed_v6")

    # Fig 10: Branch A2 PHY/MAC & Beacon-Drop Blackout Annotation
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 4.25))
    p_tiers = ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]
    pt_lbls = ["PHY\nNormal", "PHY\nMedium", "PHY\nHigh", "PHY\nBurst"]
    p_pols = [
        ("Nominal_QECO_Fixed_EWMA", "Nom.-Fixed (EWMA)", "#0891b2"),
        ("Greedy_WasteMin_EWMA", "Greedy+WM (EWMA)", "#d97706"),
        ("Stress_QECO_Aligned_EWMA", "Stress-Al. (EWMA)", "#54a24b"),
        ("CMDP_DRL_EWMA", "CMDP-DRL (EWMA)", "#9333ea"),
        ("Lyapunov_DPP_EWMA", "Lyap.-DPP (EWMA)", "#ec4899"),
        ("Binary_SafeRL_EWMA", "Binary-SafeRL (EWMA)", "#9c755f"),
        ("ZeroRetrain_NomFixed_EWMA", "Zero-R. Nom. (EWMA)", "#dc2626"),
        ("Q_Shield_CoTrained_EWMA", "Co-Tr. (EWMA)", "#16a34a"),
        ("Q_Shield_NoQ_Aligned_RawCSI", "No-Q (Raw CSI)", "#6b7280"),
        ("Q_Shield_CoTrained_OraclePHY", "Co-Tr. (Raw CSI)", "#111827"),
    ]
    xp = np.arange(len(p_tiers)); wp = 0.082
    for ax, mk, yl, sc_val, tit in (
        (ax1, "ue_energy_per_completed_task_j", "UE Energy / Completed (J/task)", 1.0, "(a) PHY/MAC: Energy ($n=10$ Fresh Seeds)"),
        (ax2, "deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) PHY/MAC: Violations ($n=10$ Fresh Seeds)"),
    ):
        for idx, (pol, lbl, col) in enumerate(p_pols):
            means = [phy10[tr][pol][mk]["mean"] * sc_val for tr in p_tiers]
            errs = [(phy10[tr][pol][mk]["ci95"][1] - phy10[tr][pol][mk]["mean"]) * sc_val for tr in p_tiers]
            ax.bar(xp + (idx - 4.5) * wp, means, wp, yerr=errs, capsize=1.2, error_kw={"elinewidth": 0.72}, label=lbl, color=col, alpha=0.93)
        ax.set_xticks(xp); ax.set_xticklabels(pt_lbls); ax.set_ylabel(yl); ax.set_title(tit); ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.set_ylim(0, 2.65); ax2.set_ylim(0, 68)
    bdrop = aux10["beacon_drop_sweep"]
    for pol, st_fmt, lbl, col in (
        ("Q_Shield_CoTrained_EWMA", "o-", "Q-Shield Co-Trained", "#16a34a"),
        ("Q_Shield_ZeroRetrain_EWMA", "s-", "Zero-Retr. (Orig.)", "#dc2626"),
        ("Greedy_Rule_EWMA", "^:", "Greedy-Rule", "#f58518"),
        ("Stress_QECO_Aligned_EWMA", "d--", "Stress-QECO-Aligned", "#54a24b"),
    ):
        items = bdrop[pol]
        ax3.plot([100 * it["beacon_drop_prob"] for it in items], [100 * it["deadline_violation_fraction"]["mean"] for it in items], st_fmt, color=col, lw=1.65, label=lbl)
    ax3.axvline(50, color="#9ca3af", linestyle=":", lw=1.0)
    ax3.annotate("100% blackout:\nEWMA lock-in (+13 pp)", xy=(99, 48.5), xytext=(55, 50.6), fontsize=7.6, color="#7f1d1d", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=0.9, color="#7f1d1d"))
    ax3.set_xlabel("Beacon Drop Prob. $p_{\\mathrm{drop}}$ (%)"); ax3.set_ylabel("Deadline Violations (%)")
    ax3.set_ylim(31.5, 54.5); ax3.set_title("(c) Beacon-Drop Tolerance & Blackout"); ax3.grid(True, linestyle="--", alpha=0.28)
    ax3.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95)
    h9, l9 = ax1.get_legend_handles_labels()
    fig.legend(h9, l9, loc="upper center", bbox_to_anchor=(0.50, 1.10), ncol=5, fontsize=8.7, frameon=True, facecolor="white", edgecolor="#d1d5db")
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    _save_fig(fig, "fig9_phy_mac_and_beacon_v6")

    # Fig 11: Alpha Sensitivity, Power Profiles, & Scalability INCLUDING Greedy+WM & ZR-NomFix
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 4.15))
    alphas = [("0.333", 0.333), ("0.500", 0.500), ("0.667", 0.667), ("1.000", 1.000)]
    for pol, st_fmt, lbl, col in (
        ("Q_Shield_CoTrained_EWMA", "o-", "Q-Shield Co-Tr.", "#111827"),
        ("Q_Shield_ZeroRetrain_EWMA", "s-", "Zero-Retr. (Orig.)", "#dc2626"),
        ("Binary_SafeRL_EWMA", "^-.", "Binary-SafeRL", "#9c755f"),
        ("Greedy_Rule_EWMA", "v:", "Greedy-Rule", "#f58518"),
        ("Stress_Aligned_EWMA", "d--", "Stress-Aligned", "#54a24b"),
    ):
        ys = [alp10[ak][pol]["ue_energy_per_completed_task_j"]["mean"] for ak, _ in alphas]
        ax1.plot([a for _, a in alphas], ys, st_fmt, color=col, lw=1.65, label=lbl)
    ax1.set_xlabel("Traffic-Proxy Compression Exponent $\\alpha$"); ax1.set_ylabel("UE Energy / Completed (J/task)")
    ax1.set_title("(a) $\\alpha$-Sensitivity on $\\mathrm{a\\_day1}$ Burst"); ax1.grid(True, linestyle="--", alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)

    pwr_profs = [("LowTX_EdgeFriendly", "Low-TX\n(2.5 / 1.2 W)"), ("Baseline_QECO", "Baseline\n(2.0 / 2.3 W)"), ("HighTX_PowerAmp", "High-TX\n(1.5 / 3.5 W)")]
    xp_p = np.arange(len(pwr_profs)); wp_p = 0.145
    for idx, (pol, lbl, col) in enumerate((
        ("Always_Local", "Always-Local (52.6% viol.)", "#9ca3af"),
        ("Binary_SafeRL", "Binary-SafeRL", "#9c755f"),
        ("Greedy_Rule_WasteMin", "Greedy+Waste-Min", "#d97706"),
        ("ZeroRetrain_On_NominalFixed", "Zero-Retr. (Nom.)", "#dc2626"),
        ("Q_Shield_CoTrained", "Q-Shield Co-Tr.", "#111827"),
    )):
        vals = []
        for pn, _ in pwr_profs:
            if pn == "Baseline_QECO":
                if pol == "Always_Local":
                    vals.append(st25["summary"]["Medium"]["Always_Local"]["ue_energy_per_completed_task_j"]["mean"])
                else:
                    vals.append(sc10["scale"]["UE20_E2"]["Medium"][pol]["ue_energy_per_completed_task_j"]["mean"])
            else:
                vals.append(pwr10[pn][pol]["ue_energy_per_completed_task_j"]["mean"])
        ax2.bar(xp_p + (idx - 2.0) * wp_p, vals, wp_p, label=lbl, color=col, alpha=0.93)
    ax2.annotate("52.6% viol.\n(0.451 J/arr.)", xy=(2 - 2.0 * wp_p, 0.96), xytext=(1.55, 1.32), fontsize=7.3, color="#374151", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=0.8, color="#4b5563"))
    ax2.set_xticks(xp_p); ax2.set_xticklabels([x[1] for x in pwr_profs]); ax2.set_ylabel("Medium UE Energy/Task (J/task)")
    ax2.set_ylim(0, 2.15)
    ax2.set_title("(b) Node Hardware Power Sensitivity"); ax2.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95)

    sc_cfgs = ["UE20_E2", "UE40_E4", "UE60_E6", "UE40_E2"]
    xsc = np.arange(len(sc_cfgs))
    for idx, (pol, lbl, col) in enumerate((
        ("Greedy_Rule_WasteMin", "Greedy+Waste-Min", "#d97706"),
        ("ZeroRetrain_On_NominalFixed", "Zero-Retr. (Nom.)", "#dc2626"),
        ("Lyapunov_DPP", "Lyapunov-DPP", "#ec4899"),
        ("Binary_SafeRL", "Binary-SafeRL", "#9c755f"),
        ("Q_Shield_CoTrained", "Q-Shield Co-Tr.", "#111827"),
    )):
        vals = [100.0 * sc10["scale"][c]["Medium"][pol]["deadline_violation_fraction"]["mean"] for c in sc_cfgs]
        errs = [100.0 * (sc10["scale"][c]["Medium"][pol]["deadline_violation_fraction"]["ci95"][1] - sc10["scale"][c]["Medium"][pol]["deadline_violation_fraction"]["mean"]) for c in sc_cfgs]
        ax3.bar(xsc + (idx - 2.0) * 0.16, vals, 0.16, yerr=errs, capsize=1.4, error_kw={"elinewidth": 0.75}, label=lbl, color=col, alpha=0.93)
    ax3.set_xticks(xsc); ax3.set_xticklabels(["(20,2)", "(40,4)", "(60,6)", "(40,2)"])
    ax3.set_ylim(0, 28.0); ax3.set_ylabel("Medium Violations (%)")
    ax3.set_title("(c) Scalability Across $(N_{\\mathrm{UE}},\\,N_{\\mathrm{edge}})$"); ax3.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax3.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout()
    _save_fig(fig, "fig10_proxy_power_scalability_v6")


def main() -> None:
    st25 = json.loads((EV5 / "static_fresh25_confirmatory_v5.json").read_text(encoding="utf-8"))
    norm25 = json.loads((EV5 / "normal_wastemin_extras_n25_v5.json").read_text(encoding="utf-8"))
    for k, v in norm25["summary"]["Normal"].items():
        st25["summary"]["Normal"][k] = v

    aux10 = json.loads((EV5 / "auxiliary_fresh10_v5.json").read_text(encoding="utf-8"))
    v6add = json.loads((EV6 / "v6_targeted_additions.json").read_text(encoding="utf-8"))
    for st, pd in v6add["static_ewma_extras_n25"].items():
        st25["summary"][st].update(pd)
    for sc, pd in v6add["dynamic_extras_fresh10"].items():
        aux10["dynamic_summary"][sc].update(pd)
    for tr, pd in v6add["phy_mac_extras_fresh10"].items():
        aux10["phy_mac_summary"][tr].update(pd)
    for md, md_blk in v6add["mismatch_ljf_and_extras_fresh10"].items():
        aux10["mismatch_summary"].setdefault(md, {})
        for st in ("Medium", "High"):
            aux10["mismatch_summary"][md].setdefault(st, {}).update(md_blk[st])
    for pn, pd in v6add["power_extras_fresh10"].items():
        aux10["power_summary"][pn].update(pd)
    for grp, gblk in v6add["scale_workload_extras_fresh10"].items():
        for cfg, cblk in gblk.items():
            aux10["scale_workload_summary"][grp][cfg]["Medium"].update(cblk["Medium"])

    ev = {
        "stress": json.loads((EV3 / "unified_stress_benchmark_10seed_v3.json").read_text(encoding="utf-8")),
        "sweep": json.loads((EV3 / "capacity_sweep_15pt_v3.json").read_text(encoding="utf-8")),
        "asr": json.loads((EV3 / "qshield_ablation_sensitivity_robustness_v3.json").read_text(encoding="utf-8")),
        "st25": st25,
        "par25": json.loads((EV5 / "matched_pareto_n25_v5.json").read_text(encoding="utf-8")),
        "aux10": aux10,
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_diagrams()
    build_data_figures(ev)
    print(f"Generated all v6-audited figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
