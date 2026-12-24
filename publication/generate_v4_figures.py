"""Generate revised v4 300-DPI IEEE vector figures (PDF + PNG) with STIX math.

Reads exclusively from `publication/evidence_v3/` and writes exclusively to
`publication/figures_v4/` (leaves all original v3 files completely untouched).
Fixes all visual, typographical, legend-overlap, and alignment defects identified
in the scientific review audit of `QShield_Final_Submission.pdf`.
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

EVID = ROOT / "publication" / "evidence_v3"
FIG_DIR = ROOT / "publication" / "figures_v4"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10.6,
    "axes.titlesize": 11.6,
    "axes.labelsize": 10.6,
    "legend.fontsize": 9.3,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.9,
})

POLICY_LABELS = {
    "Original_QECO": "Original QECO (Frozen)",
    "Nominal_QECO_Fixed": "Nominal-QECO-Fixed",
    "Always_Local": "Always-Local",
    "Fixed_Edge_0": "Fixed-Edge-0",
    "Greedy_Rule": "Greedy-Rule",
    "Stress_QECO_Aligned": "Stress-QECO-Aligned",
    "CMDP_DRL": "CMDP-DRL",
    "Lyapunov_DPP": "Lyapunov-DPP",
    "Binary_SafeRL": "Binary-SafeRL",
    "Q_Shield_ZeroRetrain": "Q-Shield (Zero-Retrain)",
    "Q_Shield_CoTrained": "Q-Shield (Co-Trained)",
}


def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png")
    plt.close(fig)


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    fc: str = "#f0f4fa",
    ec: str = "#2b4c7e",
    title_fc: str = "#1e3a8a",
    title_fs: float = 8.4,
    body_fs: float = 7.4,
    title_pad: float = 0.028,
    body_shift: float = -0.032,
    linespacing: float = 1.28,
) -> None:
    rect = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.35,
        zorder=2,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2.0,
        y + h - title_pad,
        title,
        ha="center",
        va="top",
        fontsize=title_fs,
        fontweight="bold",
        color=title_fc,
        zorder=3,
    )
    ax.text(
        x + w / 2.0,
        y + h / 2.0 + body_shift,
        body,
        ha="center",
        va="center",
        fontsize=body_fs,
        color="#111827",
        linespacing=linespacing,
        zorder=3,
    )


def build_diagrams() -> None:
    # ------------------------------------------------------------------
    # Fig 1: Dual-Regime Experimental Architecture (Large crisp box text!)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.6, 4.55))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _draw_box(
        ax, 0.015, 0.66, 0.46, 0.31,
        "Branch A1: Traffic-Proxy Stress",
        "Factory captures ($\\mathrm{a\\_day1},\\,\\mathrm{s\\_day1}$)\n"
        "$C_{\\mathrm{eff}}(M) = C_{\\mathrm{nom}}\\max(M^{-0.5},\\,0.25)$\n"
        "Static tiers (14.0–4.5), bursts, R1–R3",
        fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=10.8, body_fs=9.6, title_pad=0.025, body_shift=-0.036, linespacing=1.34,
    )
    _draw_box(
        ax, 0.525, 0.66, 0.46, 0.31,
        "Branch A2: 5.2 GHz Wireless PHY/MAC",
        "Log-distance PL + AR(1) Rician/Rayleigh\n"
        "7-tier MCS (0–16 Mbps) + ARQ ($N_{\\mathrm{ARQ}}=3$)\n"
        "Interference, MAC contention & beacon drops",
        fc="#f0fdf4", ec="#15803d", title_fc="#14532d", title_fs=10.8, body_fs=9.6, title_pad=0.025, body_shift=-0.036, linespacing=1.34,
    )
    _draw_box(
        ax, 0.08, 0.37, 0.84, 0.21,
        "Shared Discrete-Slot IIoT-MEC Core & Power Ledger",
        "$N_{\\mathrm{UE}}$ UEs, $N_{\\mathrm{edge}}$ servers, slot $\\Delta t=0.1$ s, deadline $D_{\\max}$\n"
        "Metrics: Energy/Task ($\\bar{E}_{\\mathrm{comp}}$), Violations ($V_{\\mathrm{viol}}$), Waste ($W_{\\mathrm{waste}}$)",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=10.8, body_fs=9.6, title_pad=0.022, body_shift=-0.034, linespacing=1.32,
    )
    _draw_box(
        ax, 0.015, 0.02, 0.46, 0.27,
        "Branch B1: Ideal Outdoor Solar EH",
        "93,438 UCLM outdoor PV records (40/13/13 d)\n"
        "Ideal Coulomb counting + SOC-barrier reward\n"
        "Nominal (2 Ah) & Tight (0.5 Ah), 72 h ENO",
        fc="#fdf2f8", ec="#be185d", title_fc="#831843", title_fs=10.8, body_fs=9.5, title_pad=0.024, body_shift=-0.036, linespacing=1.32,
    )
    _draw_box(
        ax, 0.525, 0.02, 0.46, 0.27,
        "Branch B2: Non-Ideal Sag & Indoor",
        "Nonlinear $V_{\\mathrm{OC}}(\\mathrm{soc})$, $R_{\\mathrm{int}}=0.30\\,\\Omega$, $V_{\\mathrm{cut}}=3.0$ V\n"
        "MPPT efficiency ($\\eta_{\\mathrm{MPPT}}=0.85$)\n"
        "Synthetic indoor sweeps (10% & 2% outdoor)",
        fc="#fef2f2", ec="#b91c1c", title_fc="#7f1d1d", title_fs=10.8, body_fs=9.5, title_pad=0.024, body_shift=-0.036, linespacing=1.32,
    )
    for x0, y0, x1, y1 in (
        (0.26, 0.648, 0.35, 0.592),
        (0.74, 0.648, 0.65, 0.592),
        (0.26, 0.302, 0.35, 0.358),
        (0.74, 0.302, 0.65, 0.358),
    ):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="<->", lw=1.6, color="#374151"),
        )
    _save_fig(fig, "fig1_system_architecture_v4")

    # ------------------------------------------------------------------
    # Fig 2: Unified Two-Stage Q-Shield Architecture (Large crisp box text!)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.8, 4.65))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _draw_box(
        ax, 0.015, 0.48, 0.455, 0.49,
        "Stage 1: Shield-in-the-Loop Co-Training",
        "Dueling MLP: $9\\!\\to\\!64\\!\\to\\!64\\!\\to\\!(V{:}1,\\,A{:}3)$ (5,060 params)\n"
        "Curriculum: $C\\in[5.5,14.5]$ + live EWMA + jitter\n"
        "Masked Double-DQN: $\\mathrm{argmax}_{a'\\in\\mathcal{F}}\\,Q_\\theta(s_{t+1}, a')$\n"
        "Reward: $-E_{\\mathrm{UE}}-E_{\\mathrm{waste}}-3.5\\,\\mathbb{I}[\\mathrm{viol}]-0.03\\,D_{\\mathrm{tot}}$",
        fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=10.5, body_fs=9.2, title_pad=0.026, body_shift=-0.038, linespacing=1.42,
    )
    _draw_box(
        ax, 0.015, 0.03, 0.455, 0.36,
        "Zero-Retrain Mode (Legacy Wrapper)",
        "Bypasses Stage 1; wraps frozen QECO weights\n"
        "Trust decay: $\\min(1,\\,\\hat{C}/C_{\\mathrm{nom}})^2$, $\\gamma_0=0.06$\n"
        "Lowest static $\\bar{E}_{\\mathrm{comp}}$ with zero retraining",
        fc="#f3f4f6", ec="#4b5563", title_fc="#1f2937", title_fs=10.5, body_fs=9.3, title_pad=0.026, body_shift=-0.038, linespacing=1.38,
    )
    _draw_box(
        ax, 0.525, 0.38, 0.46, 0.59,
        "Stage 2: Causal Runtime Shield (0.076 ms CPU)",
        "1. FIFO lookahead over $a\\in\\{0,\\dots,N_{\\mathrm{edge}}\\}$\n"
        "2. Feasible ($\\mathcal{F}\\neq\\emptyset$): trust-gated $Q$-score\n"
        "   $\\hat{E}(a) + \\lambda_{\\mathrm{bal}}\\hat{u}_e(a) - \\gamma_Q\\tilde{A}_Q(s_t, a)$\n"
        "3. Infeasible ($\\mathcal{F}=\\emptyset$): waste-min fallback\n"
        "   $\\mathrm{argmin}_a\\,[\\hat{E}_{\\mathrm{waste}}(a) + \\lambda_{\\mathrm{blk}}\\hat{B}(a)]$",
        fc="#f0fdf4", ec="#15803d", title_fc="#14532d", title_fs=10.4, body_fs=9.2, title_pad=0.026, body_shift=-0.038, linespacing=1.42,
    )
    _draw_box(
        ax, 0.525, 0.03, 0.46, 0.27,
        "Online EWMA + 100 ms AP Beacon",
        "Active TX: asymmetric EWMA ($\\alpha_\\downarrow=0.50,\\,\\alpha_\\uparrow=0.25$)\n"
        "Innovation $\\bar{\\iota}_{t,u}$; idle UEs blend 15% beacon",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=10.4, body_fs=9.2, title_pad=0.025, body_shift=-0.038, linespacing=1.36,
    )
    ax.annotate("", xy=(0.513, 0.72), xytext=(0.482, 0.72), arrowprops=dict(arrowstyle="->", lw=1.8, color="#1d4ed8"))
    ax.annotate("", xy=(0.513, 0.52), xytext=(0.482, 0.24), arrowprops=dict(arrowstyle="->", lw=1.7, linestyle="--", color="#4b5563"))
    ax.annotate("", xy=(0.755, 0.368), xytext=(0.755, 0.312), arrowprops=dict(arrowstyle="<->", lw=1.7, color="#b45309"))
    _save_fig(fig, "fig2_qshield_architecture_v4")

    # ------------------------------------------------------------------
    # Fig 3: Stage 2 Runtime Decision Flowchart (Large crisp boxes + diamond!)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.6, 5.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rect_top = mpatches.FancyBboxPatch(
        (0.06, 0.875), 0.88, 0.092,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#eef4ff", edgecolor="#1d4ed8", linewidth=1.4, zorder=2,
    )
    ax.add_patch(rect_top)
    ax.text(
        0.50, 0.921,
        "Task Arrival at UE $u$: $(s, d, D_{\\max})$, Queues, Capacity $\\hat{C}_{t,u}$ & Innovation $\\bar{\\iota}_{t,u}$",
        ha="center", va="center", fontsize=10.6, fontweight="bold", color="#1e3a8a", zorder=3,
    )

    _draw_box(
        ax, 0.02, 0.655, 0.445, 0.16,
        "1. Query DRL Policy Backbone",
        "Co-Trained D3QN (or Frozen QECO)\n"
        "Compute $Q(s_t, a)$ & $a_{\\mathrm{nom}}=\\mathrm{argmax}_a\\,Q$",
        fc="#eef4ff", ec="#1d4ed8", title_fc="#1e3a8a", title_fs=10.5, body_fs=9.5, title_pad=0.018, body_shift=-0.028, linespacing=1.34,
    )
    _draw_box(
        ax, 0.535, 0.655, 0.445, 0.16,
        "2. Causal FIFO Lookahead",
        "Simulate Local ($a=0$) & Edges ($a\\geq 1$)\n"
        "Predict $(D_{\\mathrm{pred}},\\,\\hat{E},\\,\\hat{u}_e,\\,\\hat{E}_{\\mathrm{waste}},\\,\\hat{B})$",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=10.5, body_fs=9.5, title_pad=0.018, body_shift=-0.028, linespacing=1.34,
    )

    cx, cy = 0.50, 0.495
    dx, dy = 0.165, 0.090
    diamond = mpatches.Polygon(
        [(cx, cy + dy), (cx + dx, cy), (cx, cy - dy), (cx - dx, cy)],
        closed=True, facecolor="#fef9c3", edgecolor="#b45309", linewidth=1.6, zorder=4,
    )
    ax.add_patch(diamond)
    ax.text(
        cx, cy + 0.002,
        "Feasible Set\n$\\mathcal{F}(s_t) \\neq \\emptyset\\,?$",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color="#78350f", linespacing=1.18, zorder=5,
    )

    _draw_box(
        ax, 0.02, 0.135, 0.45, 0.225,
        "3a. Trust-Gated Feasible Scoring",
        "Trust gate: $\\gamma_Q = \\gamma_{\\mathrm{base}}\\,g_{\\mathrm{cap}}(\\hat{C}_u)\\,g_{\\mathrm{inn}}(\\bar{\\iota}_u)$\n"
        "Normalize $\\tilde{A}_Q\\in[0,1]$ over $\\mathcal{F}(s_t)$\n"
        "$a^* = \\mathrm{argmin}_{a\\in\\mathcal{F}}\\,(\\hat{E} + \\lambda_{\\mathrm{bal}}\\hat{u}_e - \\gamma_Q\\tilde{A}_Q)$",
        fc="#f0fdf4", ec="#15803d", title_fc="#14532d", title_fs=10.4, body_fs=9.3, title_pad=0.020, body_shift=-0.030, linespacing=1.38,
    )
    _draw_box(
        ax, 0.53, 0.135, 0.45, 0.225,
        "3b. Waste-Minimization Fallback",
        "All candidate routes miss deadline $D_{\\max}$\n"
        "Avoid burning RF power on doomed $a_{\\mathrm{nom}}$\n"
        "$a^*_{\\mathrm{infeas}} = \\mathrm{argmin}_a\\,[\\hat{E}_{\\mathrm{waste}}(a) + \\lambda_{\\mathrm{blk}}\\hat{B}(a)]$",
        fc="#fef2f2", ec="#b91c1c", title_fc="#7f1d1d", title_fs=10.4, body_fs=9.3, title_pad=0.020, body_shift=-0.030, linespacing=1.38,
    )

    rect_bot = mpatches.FancyBboxPatch(
        (0.05, 0.018), 0.90, 0.072,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#f5f3ff", edgecolor="#6d28d9", linewidth=1.4, zorder=2,
    )
    ax.add_patch(rect_bot)
    ax.text(
        0.50, 0.054,
        "Execute $a_u^*(t)$ $\\rightarrow$ Update Asymmetric EWMA ($\\hat{C}_{t,u},\\,\\bar{\\iota}_{t,u}$) & Masked Replay Buffer",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color="#4c1d95", zorder=3,
    )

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
    _save_fig(fig, "fig3_qshield_flowchart_v4")


def build_data_figures(ev: dict) -> None:
    dyn = ev["dyn"]
    sweep = ev["sweep"]
    stress = ev["stress"]
    asr = ev["asr"]
    eh = ev["eh"]
    phy = ev["phy"]
    b2 = ev["b2"]
    sc = ev["scale"]

    # ------------------------------------------------------------------
    # Fig 4: EWMA Workflow & Empirical R1 Tracking (Large box text & legend!)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.95))
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    _draw_box(
        ax1, 0.015, 0.55, 0.97, 0.41,
        "Active TX: Local Causal Observation",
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
        "Drop-resilient: active TX tracks locally without beacons",
        fc="#fffbeb", ec="#b45309", title_fc="#78350f", title_fs=10.3, body_fs=9.1, title_pad=0.026, body_shift=-0.036, linespacing=1.38,
    )
    ax1.annotate("", xy=(0.50, 0.462), xytext=(0.50, 0.538), arrowprops=dict(arrowstyle="<->", lw=1.6, color="#374151"))
    ax1.set_title("(a) Asymmetric EWMA & Beacon Sync", pad=6)

    trk = dyn["summary"]["R1_StepDrop"]["ewma_tracking_trajectory"]
    slots = np.array(trk["slots"])
    c_true = np.array(trk["true_capacity"])
    c_est = np.array(trk["estimated_capacity_mean"])
    c_sd = np.array(trk["estimated_capacity_sd"])
    inn = np.array(trk["innovation_mean"])

    ax2.plot(slots, c_true, "k--", lw=1.6, label="True $C_{\\mathrm{eff}}(t)$")
    ax2.plot(slots, c_est, "-", color="#1d4ed8", lw=1.8, label="EWMA $\\hat{C}(t)$")
    ax2.fill_between(slots, c_est - c_sd, c_est + c_sd, color="#1d4ed8", alpha=0.18, label="$\\pm 1$ Seed SD")
    ax2.set_xlabel("Slot Index $t$ ($\\Delta t = 0.1$ s)")
    ax2.set_ylabel("Capacity (units/s)", color="#1d4ed8")
    ax2.set_ylim(4.8, 17.6)
    ax2.set_title("(b) R1 Step-Drop Tracking (10 Seeds)", pad=6)
    ax2.grid(True, linestyle="--", alpha=0.28)

    ax2_r = ax2.twinx()
    ax2_r.plot(slots, inn, ":", color="#dc2626", lw=1.7, label="Innovation $\\bar{\\iota}(t)$")
    ax2_r.set_ylabel("Innovation $\\bar{\\iota}(t)$", color="#dc2626")
    ax2_r.set_ylim(-0.02, 0.72)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        l1 + l2, lb1 + lb2,
        loc="upper center", bbox_to_anchor=(0.50, 0.99),
        ncol=2, fontsize=8.4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#d1d5db",
    )
    plt.tight_layout()
    _save_fig(fig, "fig4_online_ewma_workflow_v4")

    # ------------------------------------------------------------------
    # Fig 5: 15-Point Operating-Region Sweep (Compact legible legends!)
    # ------------------------------------------------------------------
    sw = sweep["sweep"]
    caps = [r["capacity"] for r in sw]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))

    ax1.plot(caps, [100.0 * r["Original_QECO"]["matched_full_work_saving_fraction"]["mean"] for r in sw],
             "s-", color="#1f77b4", markersize=4.4, lw=1.6, label="Orig. QECO")
    ax1.plot(caps, [100.0 * r["Q_Shield_ZeroRetrain"]["matched_full_work_saving_fraction"]["mean"] for r in sw],
             "o-", color="#dc2626", markersize=4.4, lw=1.6, label="Zero-Retrain")
    ax1.plot(caps, [100.0 * r["Q_Shield_CoTrained"]["matched_full_work_saving_fraction"]["mean"] for r in sw],
             "P-", color="#15803d", markersize=4.8, lw=1.6, label="Co-Trained")
    ax1.axhline(0.0, color="#111827", linestyle=":", lw=1.0)
    for d_val, c_star, col in ((0.297, 10.0673, "#15803d"), (0.397, 7.5315, "#7e22ce")):
        ax1.axvline(c_star, color=col, linestyle="--", lw=1.2, label=f"$C_x^*({d_val})={c_star:.2f}$")
    ax1.invert_xaxis()
    ax1.set_xlabel("Capacity $C_{\\mathrm{eff}}$ (units/s)")
    ax1.set_ylabel("Matched Energy Saving (%)")
    ax1.set_title("(a) Analytic vs. Empirical Crossover")
    ax1.grid(True, linestyle="--", alpha=0.28)
    ax1.legend(loc="lower left", fontsize=8.6, frameon=True, facecolor="white", framealpha=0.95)

    for pol, style, col, lbl in (
        ("Original_QECO", "s--", "#4c78a8", "Orig. QECO"),
        ("Nominal_QECO_Fixed", "v--", "#0891b2", "Nom.-Fixed"),
        ("Greedy_Rule", "^:", "#f58518", "Greedy-Rule"),
        ("CMDP_DRL", "d-.", "#9333ea", "CMDP-DRL"),
        ("Lyapunov_DPP", "*-.", "#db2777", "Lyap.-DPP"),
        ("Stress_QECO_Aligned", "h:", "#16a34a", "Stress-Al."),
        ("Q_Shield_ZeroRetrain", "o-", "#dc2626", "Zero-Retr."),
        ("Q_Shield_CoTrained", "P-", "#111827", "Co-Trained"),
    ):
        ax2.plot(
            caps,
            [r[pol]["ue_energy_per_completed_task_j"]["mean"] for r in sw],
            style, color=col, label=lbl, markersize=4.0, lw=1.45,
        )
    al_j = stress["summary"]["Normal"]["Always_Local"]["ue_energy_per_completed_task_j"]["mean"]
    ax2.axhline(al_j, color="#6b7280", linestyle="--", lw=1.2, label=f"Local ({al_j:.2f} J/c)")
    for d_val, c_star, col, x_off in ((0.297, 10.0673, "#15803d", 0.15), (0.397, 7.5315, "#7e22ce", 0.15)):
        ax2.axvline(c_star, color=col, linestyle="--", lw=1.1, alpha=0.82)
        ax2.text(
            c_star - x_off, 0.67, f"$C_x^*({d_val})$",
            color=col, fontsize=8.5, fontweight="bold", ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
        )
    ax2.invert_xaxis()
    ax2.set_ylim(0.62, 2.26)
    ax2.set_xlabel("Capacity $C_{\\mathrm{eff}}$ (units/s)")
    ax2.set_ylabel("Energy / Completed Task (J/task)")
    ax2.set_title("(b) SLA-Adjusted Efficiency (10 Seeds)")
    ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.0, ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout()
    _save_fig(fig, "fig5_operating_region_sweep_v4")

    # ------------------------------------------------------------------
    # Fig 6: Static 10-Seed Comparison (Clean shared 5-col top legend!)
    # ------------------------------------------------------------------
    regimes = ["Normal", "Medium", "High", "Extreme_OOD"]
    reg_labels = ["Normal\n(14.0)", "Medium\n(8.49)", "High\n(6.33)", "Ext.-OOD\n(4.50)"]
    pols = [
        "Original_QECO", "Nominal_QECO_Fixed", "Always_Local", "Greedy_Rule",
        "Stress_QECO_Aligned", "CMDP_DRL", "Lyapunov_DPP", "Binary_SafeRL",
        "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained",
    ]
    cols = ["#4c78a8", "#0891b2", "#9ca3af", "#f58518", "#54a24b", "#9333ea", "#ec4899", "#9c755f", "#dc2626", "#111827"]
    x = np.arange(len(regimes))
    width = 0.082
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.15))
    specs = [
        ("ue_energy_per_completed_task_j", "UE Energy / Completed (J/task)", 1.0, "(a) SLA-Adjusted Energy"),
        ("deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) Deadline Violation Rate"),
        ("wasted_ue_energy_fraction", "Wasted UE Energy (%)", 100.0, "(c) Wasted Energy Fraction"),
    ]
    for ax, (mk, yl, sc_val, tit) in zip(axes, specs):
        for idx, (pol, col) in enumerate(zip(pols, cols)):
            means = [stress["summary"][r][pol][mk]["mean"] * sc_val for r in regimes]
            errs = [(stress["summary"][r][pol][mk]["ci95"][1] - stress["summary"][r][pol][mk]["mean"]) * sc_val for r in regimes]
            ax.bar(
                x + (idx - 4.5) * width, means, width,
                yerr=errs, capsize=1.5, error_kw={"elinewidth": 0.8},
                label=POLICY_LABELS.get(pol, pol), color=col, alpha=0.93,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(reg_labels)
        ax.set_ylabel(yl)
        ax.set_title(tit)
        ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    axes[0].set_ylim(0, 2.22)
    axes[1].set_ylim(0, 58)
    axes[2].set_ylim(0, 62)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09),
        ncol=5, fontsize=9.4, frameon=True, facecolor="white", edgecolor="#d1d5db",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    _save_fig(fig, "fig6_static_baselines_10seed_v4")

    # ------------------------------------------------------------------
    # Fig 7: Ablation, Envelope OOD, R2 Noise (lower-right legend!), 72h ENO
    # ------------------------------------------------------------------
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10.2, 6.75))
    abl = asr["ablation_ladder"]
    stgs = abl["stage_order"]
    short_stgs = ["L0", "L1", "L2", "L3", "L3b", "L4", "L5", "L6"]
    xa = np.arange(len(stgs))
    med_m = [100 * abl["summary"]["Medium"][s]["violation_rate"]["mean"] for s in stgs]
    med_e = [100 * (abl["summary"]["Medium"][s]["violation_rate"]["ci95"][1] - abl["summary"]["Medium"][s]["violation_rate"]["mean"]) for s in stgs]
    hi_m = [100 * abl["summary"]["High"][s]["violation_rate"]["mean"] for s in stgs]
    hi_e = [100 * (abl["summary"]["High"][s]["violation_rate"]["ci95"][1] - abl["summary"]["High"][s]["violation_rate"]["mean"]) for s in stgs]
    ax1.bar(xa - 0.19, med_m, 0.36, yerr=med_e, capsize=2.0, label="Medium Stress ($C=8.49$)", color="#3b82f6")
    ax1.bar(xa + 0.19, hi_m, 0.36, yerr=hi_e, capsize=2.0, label="High Stress ($C=6.33$)", color="#dc2626")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(short_stgs)
    ax1.set_ylim(0, 42)
    ax1.set_ylabel("Deadline Violation Rate (%)")
    ax1.set_title("(a) 8-Stage Reconciled Ablation Ladder (10 Seeds)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor="white")

    g_on = asr["hyperparameter_sensitivity"]["gamma_in_cotrained_envelope"]["Extreme_OOD"]
    g_off = asr["hyperparameter_sensitivity"]["gamma_in_cotrained_ungated"]["Extreme_OOD"]
    ax2.plot([x["param"] for x in g_on], [x["j_per_completed"]["mean"] for x in g_on], "o-", color="#15803d", lw=1.7, label="Envelope Gate ON")
    ax2.plot([x["param"] for x in g_off], [x["j_per_completed"]["mean"] for x in g_off], "s--", color="#dc2626", lw=1.7, label="Envelope Gate OFF")
    ax2.axvline(0.38, color="#6b7280", linestyle=":", lw=1.1, label="Default $\\gamma_{\\mathrm{in}}=0.38$")
    ax2.set_xlabel("In-Distribution Q-Weight $\\gamma_{\\mathrm{in}}$")
    ax2.set_ylabel("UE Energy / Completed at OOD ($C=4.5$)")
    ax2.set_ylim(1.179, 1.201)
    ax2.set_title("(b) Envelope Gate OOD Safeguard (10 Seeds)")
    ax2.grid(True, linestyle="--", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=9.2, frameon=True, facecolor="white")

    for pol, st_fmt, lbl, col in (
        ("Q_Shield_CoTrained_Noisy", "o-", "Q-Shield (Co-Trained)", "#111827"),
        ("Q_Shield_Noisy", "s-", "Q-Shield (Zero-Retrain)", "#dc2626"),
        ("Greedy_Noisy", "^:", "Greedy-Rule", "#f58518"),
        ("Stress_QECO_Aligned_Noisy", "d--", "Stress-QECO-Aligned", "#15803d"),
    ):
        items = asr["robustness_sweeps"]["R2_NoisyCap"]["Medium"][pol]
        ax3.plot([100 * it["sigma"] for it in items], [100 * it["violation_rate"]["mean"] for it in items], st_fmt, color=col, lw=1.7, label=lbl)
    ax3.set_xlabel("Capacity Estimation Noise Std. Dev. $\\sigma$ (%)")
    ax3.set_ylabel("Medium-Stress Violations (%)")
    ax3.set_ylim(9.6, 17.0)
    ax3.set_title("(c) R2 Noise Robustness at Medium Stress (10 Seeds)")
    ax3.grid(True, linestyle="--", alpha=0.28)
    # Lower right is completely empty across sigma in [12, 30]%, y in [9.6, 12.6]!
    ax3.legend(loc="lower right", fontsize=9.1, frameon=True, facecolor="white", framealpha=0.95)

    for prof, st_fmt, lbl, col in (
        ("Outdoor_100pct", "o-", "Outdoor 100% (Ideal)", "#15803d"),
        ("Synthetic_Indoor_10pct", "^:", "Synth. Indoor 10% (Non-Ideal)", "#f58518"),
        ("Synthetic_Indoor_2pct", "d--", "Synth. Indoor 2% (Non-Ideal)", "#dc2626"),
    ):
        key = "ideal_battery" if prof == "Outdoor_100pct" else "nonideal_battery"
        rows_b = b2["eno_72h_ideal_vs_nonideal"][prof][key]
        ax4.plot([100 * r["duty_cycle"] for r in rows_b], [r["final_soc_pct"] for r in rows_b], st_fmt, color=col, lw=1.6, label=lbl)
    rows_no = b2["eno_72h_ideal_vs_nonideal"]["Outdoor_100pct"]["nonideal_battery"]
    ax4.plot([100 * r["duty_cycle"] for r in rows_no], [r["final_soc_pct"] for r in rows_no], "s--", color="#2563eb", lw=1.6, label="Outdoor 100% (Non-Ideal)")
    ax4.axvline(1.733, color="#15803d", linestyle=":", lw=1.0, alpha=0.8)
    ax4.axvline(1.418, color="#2563eb", linestyle=":", lw=1.0, alpha=0.8)
    ax4.text(1.98, 54.0, "$\\delta^*_{\\mathrm{ideal}}=1.73\\%$", fontsize=8.4, color="#15803d", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    ax4.text(1.26, 36.5, "$\\delta^*_{\\mathrm{non}}=1.42\\%$", fontsize=8.4, color="#2563eb", fontweight="bold", ha="right",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86))
    ax4.set_xscale("log")
    ax4.set_ylim(-4, 106)
    ax4.set_xlabel("Duty Cycle (%) [log scale]")
    ax4.set_ylabel("72 h Terminal Battery SOC (%)")
    ax4.set_title("(d) 72 h ENO: Ideal vs. Non-Ideal & Synthetic Indoor")
    ax4.grid(True, linestyle="--", alpha=0.28)
    ax4.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout()
    _save_fig(fig, "fig7_ablation_sens_robust_v4")

    # ------------------------------------------------------------------
    # Fig 8: Dynamic Smart-Factory Bursts & R1/R3 (Shared top legend!)
    # ------------------------------------------------------------------
    scs = ["a_day1_validation_burst", "s_day1_validation_burst", "R1_StepDrop", "R3_AdversarialOsc"]
    sc_lbls = ["a_day1 Burst", "s_day1 Burst", "R1 Step-Drop", "R3 Adv. Osc."]
    d_pols = [
        ("Original_QECO", "Original QECO", "#4c78a8"),
        ("Greedy_Oracle", "Greedy (Oracle)", "#f58518"),
        ("Stress_QECO_Aligned_Oracle", "Stress-Aligned", "#54a24b"),
        ("CMDP_DRL_Oracle", "CMDP-DRL", "#9333ea"),
        ("Lyapunov_DPP_Oracle", "Lyapunov-DPP", "#ec4899"),
        ("Binary_SafeRL_Oracle", "Binary-SafeRL", "#9c755f"),
        ("Q_Shield_ZeroRetrain_Oracle", "Q-Shield Zero-R. (Or.)", "#dc2626"),
        ("Q_Shield_CoTrained_Oracle", "Q-Shield Co-Tr. (Or.)", "#111827"),
        ("Q_Shield_CoTrained_EWMA", "Q-Shield Co-Tr. (EWMA)", "#16a34a"),
    ]
    xd = np.arange(len(scs))
    wd = 0.09
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    for ax, mk, yl, sc_val, tit in (
        (ax1, "ue_energy_per_completed_task_j", "UE Energy / Completed (J/task)", 1.0, "(a) Dynamic Traces: Energy per Completed Task"),
        (ax2, "deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) Dynamic Traces: Deadline Violation Rate"),
    ):
        for idx, (pol, lbl, col) in enumerate(d_pols):
            means = [dyn["summary"][s][pol][mk]["mean"] * sc_val for s in scs]
            errs = [(dyn["summary"][s][pol][mk]["ci95"][1] - dyn["summary"][s][pol][mk]["mean"]) * sc_val for s in scs]
            ax.bar(
                xd + (idx - 4.0) * wd, means, wd,
                yerr=errs, capsize=1.5, error_kw={"elinewidth": 0.8},
                label=lbl, color=col, alpha=0.93,
            )
        ax.set_xticks(xd)
        ax.set_xticklabels(sc_lbls)
        ax.set_ylabel(yl)
        ax.set_title(tit)
        ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.set_ylim(0, 1.32)
    ax2.set_ylim(0, 27.5)

    h8, l8 = ax1.get_legend_handles_labels()
    fig.legend(
        h8, l8, loc="upper center", bbox_to_anchor=(0.5, 1.10),
        ncol=5, fontsize=9.2, frameon=True, facecolor="white", edgecolor="#d1d5db",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    _save_fig(fig, "fig8_dynamic_traces_10seed_v4")

    # ------------------------------------------------------------------
    # Fig 9: Branch A2 PHY/MAC & Beacon Drop (Shared centered top legend!)
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 4.25))
    p_tiers = ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]
    pt_lbls = ["PHY\nNormal", "PHY\nMedium", "PHY\nHigh", "PHY\nBurst"]
    p_pols = [
        ("Original_QECO", "Original QECO", "#4c78a8"),
        ("Greedy_Rule_EWMA", "Greedy (EWMA)", "#f58518"),
        ("Stress_QECO_Aligned_EWMA", "Stress-Aligned (EWMA)", "#54a24b"),
        ("CMDP_DRL_EWMA", "CMDP-DRL (EWMA)", "#9333ea"),
        ("Lyapunov_DPP_EWMA", "Lyapunov-DPP (EWMA)", "#ec4899"),
        ("Binary_SafeRL_EWMA", "Binary-SafeRL (EWMA)", "#9c755f"),
        ("Q_Shield_ZeroRetrain_EWMA", "Q-Shield Zero-R. (EWMA)", "#dc2626"),
        ("Q_Shield_CoTrained_EWMA", "Q-Shield Co-Tr. (EWMA)", "#16a34a"),
        ("Q_Shield_CoTrained_OraclePHY", "Q-Shield Co-Tr. (CSI)", "#111827"),
    ]
    xp = np.arange(len(p_tiers))
    wp = 0.09
    for ax, mk, yl, sc_val, tit in (
        (ax1, "ue_energy_per_completed_task_j", "UE Energy / Completed (J/task)", 1.0, "(a) PHY/MAC: Energy per Task"),
        (ax2, "deadline_violation_fraction", "Deadline Violations (%)", 100.0, "(b) PHY/MAC: Violation Rate"),
    ):
        for idx, (pol, lbl, col) in enumerate(p_pols):
            means = [phy["summary"][tr][pol][mk]["mean"] * sc_val for tr in p_tiers]
            errs = [(phy["summary"][tr][pol][mk]["ci95"][1] - phy["summary"][tr][pol][mk]["mean"]) * sc_val for tr in p_tiers]
            ax.bar(
                xp + (idx - 4.0) * wp, means, wp,
                yerr=errs, capsize=1.5, error_kw={"elinewidth": 0.8},
                label=lbl, color=col, alpha=0.93,
            )
        ax.set_xticks(xp)
        ax.set_xticklabels(pt_lbls)
        ax.set_ylabel(yl)
        ax.set_title(tit)
        ax.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax1.set_ylim(0, 4.75)
    ax2.set_ylim(0, 90)

    for pol, st_fmt, lbl, col in (
        ("Q_Shield_CoTrained_EWMA", "o-", "Q-Shield Co-Trained", "#16a34a"),
        ("Q_Shield_ZeroRetrain_EWMA", "s-", "Q-Shield Zero-Retrain", "#dc2626"),
        ("Greedy_Rule_EWMA", "^:", "Greedy-Rule", "#f58518"),
        ("Stress_QECO_Aligned_EWMA", "d--", "Stress-QECO-Aligned", "#54a24b"),
    ):
        items = phy["beacon_drop_sweep"]["PHY_Dynamic_Burst"][pol]
        ax3.plot(
            [100 * it["beacon_drop_prob"] for it in items],
            [100 * it["deadline_violation_fraction"]["mean"] for it in items],
            st_fmt, color=col, lw=1.65, label=lbl,
        )
    ax3.set_xlabel("Beacon Drop Probability $p_{\\mathrm{drop}}$ (%)")
    ax3.set_ylabel("Deadline Violations (%)")
    ax3.set_ylim(31.5, 55.0)
    ax3.set_title("(c) Beacon-Drop Resilience (Dynamic Burst)")
    ax3.grid(True, linestyle="--", alpha=0.28)
    ax3.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.95)

    h9, l9 = ax1.get_legend_handles_labels()
    fig.legend(
        h9, l9, loc="upper center", bbox_to_anchor=(0.50, 1.10),
        ncol=5, fontsize=9.1, frameon=True, facecolor="white", edgecolor="#d1d5db",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    _save_fig(fig, "fig9_phy_mac_and_beacon_v4")

    # ------------------------------------------------------------------
    # Fig 10: Branch B1 6-Block, Branch B2 Non-Ideal, and Scalability
    # (Shared top legend over (a)-(b) eliminates error-bar overlap!)
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 4.2))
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
    eh_modes = (
        ("NonEH_Enabled", "Non-EH Retrained", "#4c78a8"),
        ("EH_v3_Enabled", "EH-QECO v3", "#54a24b"),
        ("EH_v3_QShield", "EH-v3 + Q-Shield", "#dc2626"),
        ("EH_v3_CoTrained_QShield", "EH-v3 + Co-Tr. Q-Shield", "#111827"),
    )
    for idx, (m_key, lbl, col) in enumerate(eh_modes):
        vals = [100.0 * eh["regimes"][rg]["summary"][st][m_key]["deadline_violation_fraction"]["mean"] for rg, st, _ in b1_blocks]
        errs = [
            100.0 * (eh["regimes"][rg]["summary"][st][m_key]["deadline_violation_fraction"]["ci95"][1]
                     - eh["regimes"][rg]["summary"][st][m_key]["deadline_violation_fraction"]["mean"])
            for rg, st, _ in b1_blocks
        ]
        ax1.bar(xb + (idx - 1.5) * wb, vals, wb, yerr=errs, capsize=1.5, error_kw={"elinewidth": 0.8}, label=lbl, color=col, alpha=0.93)
    ax1.set_xticks(xb)
    ax1.set_xticklabels([x[2] for x in b1_blocks], fontsize=9.0)
    ax1.set_ylim(0, 29.0)
    ax1.set_ylabel("Deadline Violations (%)")
    ax1.set_title("(a) Branch B1: Full 6-Block EH Matrix")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.28)

    b2_profs = ["Outdoor_100pct", "Synthetic_Indoor_10pct", "Synthetic_Indoor_2pct"]
    b2_lbls = ["Outdoor\n100%", "Synth. Ind.\n10%", "Synth. Ind.\n2%"]
    xb2 = np.arange(len(b2_profs))
    for idx, (m_key, lbl, col) in enumerate(eh_modes):
        vals = [100.0 * b2["tight_reserve_summary"][pr]["High"][m_key]["deadline_violation_fraction"]["mean"] for pr in b2_profs]
        errs = [
            100.0 * (b2["tight_reserve_summary"][pr]["High"][m_key]["deadline_violation_fraction"]["ci95"][1]
                     - b2["tight_reserve_summary"][pr]["High"][m_key]["deadline_violation_fraction"]["mean"])
            for pr in b2_profs
        ]
        ax2.bar(xb2 + (idx - 1.5) * wb, vals, wb, yerr=errs, capsize=1.8, error_kw={"elinewidth": 0.8}, label=lbl, color=col, alpha=0.93)
    ax2.set_xticks(xb2)
    ax2.set_xticklabels(b2_lbls)
    ax2.set_ylim(0, 33.0)
    ax2.set_ylabel("High-Stress Violations (%)")
    ax2.set_title("(b) Branch B2: Non-Ideal Tight Reserve (High)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.28)

    sc_cfgs = ["UE20_E2", "UE40_E4", "UE60_E6", "UE40_E2"]
    xsc = np.arange(len(sc_cfgs))
    for idx, (pol, lbl, col) in enumerate((
        ("Greedy_Rule", "Greedy-Rule", "#f58518"),
        ("Lyapunov_DPP", "Lyapunov-DPP", "#ec4899"),
        ("Stress_QECO_Aligned", "Stress-Aligned", "#54a24b"),
        ("Binary_SafeRL", "Binary-SafeRL", "#9c755f"),
        ("Q_Shield_CoTrained", "Q-Shield Co-Tr.", "#111827"),
    )):
        vals = [100.0 * sc["summary"]["scale"][c]["Medium"][pol]["deadline_violation_fraction"]["mean"] for c in sc_cfgs]
        errs = [
            100.0 * (sc["summary"]["scale"][c]["Medium"][pol]["deadline_violation_fraction"]["ci95"][1]
                     - sc["summary"]["scale"][c]["Medium"][pol]["deadline_violation_fraction"]["mean"])
            for c in sc_cfgs
        ]
        ax3.bar(xsc + (idx - 2.0) * 0.16, vals, 0.16, yerr=errs, capsize=1.5, error_kw={"elinewidth": 0.8}, label=lbl, color=col, alpha=0.93)
    ax3.set_xticks(xsc)
    ax3.set_xticklabels(["(20,2)", "(40,4)", "(60,6)", "(40,2)"])
    ax3.set_ylim(0, 29.0)
    ax3.set_ylabel("Medium-Stress Violations (%)")
    ax3.set_title("(c) Scalability Across $(N_{\\mathrm{UE}},\\,N_{\\mathrm{edge}})$")
    ax3.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax3.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    h10, l10 = ax1.get_legend_handles_labels()
    fig.legend(
        h10, l10, loc="upper center", bbox_to_anchor=(0.36, 1.07),
        ncol=4, fontsize=9.3, frameon=True, facecolor="white", edgecolor="#d1d5db",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    _save_fig(fig, "fig10_branch_b_and_scalability_v4")


def main() -> None:
    ev = {
        "stress": json.loads((EVID / "unified_stress_benchmark_10seed_v3.json").read_text(encoding="utf-8")),
        "sweep": json.loads((EVID / "capacity_sweep_15pt_v3.json").read_text(encoding="utf-8")),
        "dyn": json.loads((EVID / "dynamic_traffic_trace_10seed_v3.json").read_text(encoding="utf-8")),
        "asr": json.loads((EVID / "qshield_ablation_sensitivity_robustness_v3.json").read_text(encoding="utf-8")),
        "eh": json.loads((EVID / "eh_v3_10seed_stratified_v3.json").read_text(encoding="utf-8")),
        "phy": json.loads((EVID / "phy_mac_validation_10seed_v3.json").read_text(encoding="utf-8")),
        "b2": json.loads((EVID / "nonideal_eh_sensitivity_v3.json").read_text(encoding="utf-8")),
        "scale": json.loads((EVID / "scalability_workload_v3.json").read_text(encoding="utf-8")),
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_diagrams()
    build_data_figures(ev)
    print(f"Generated all 10 revised v4 vector figures (PDF + 300-DPI PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
