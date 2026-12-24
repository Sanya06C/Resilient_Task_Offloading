"""Generate all 8 publication-quality IEEE figures (vector PDF + 300-DPI PNG) from verified Phase 1 data.

Figures generated under publication/figures_v2/:
  fig1_system_architecture       - Overall IIoT-MEC system & dual-regime research architecture
  fig2_qshield_architecture      - Unified Two-Stage Q-Shield (Shield-in-the-Loop Co-Training + Runtime Shield)
  fig3_qshield_flowchart         - Q-Shield runtime decision flowchart (enlarged print-legible typography)
  fig4_online_ewma_workflow      - Online EWMA + Innovation tracker workflow & real step-drop trajectory
  fig5_analytic_operating_region - Analytical break-even boundaries & 15-point empirical sweep (aligned lines)
  fig6_static_and_dynamic_stress - Dynamic factory bursts, R1 step-drop, and R3 adversarial oscillation
  fig7_baseline_comparison_10seed- Unified 10-seed static comparison (J/completed, violations, wasted energy)
  fig8_ablation_sens_robust_eh   - 8-stage ablation, envelope OOD gate sweep, 0-30% noise robustness & 72h ENO
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "publication" / "evidence_v2"
FIG_DIR = ROOT / "publication" / "figures_v2"

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _box(ax, x, y, w, h, text, fc="#eaf2f8", ec="#2c5f8a", lw=1.15, fs=7.8, bold=False, tc="#111111", ls_space=1.28):
    rect = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fs, fontweight="bold" if bold else "normal", color=tc,
        linespacing=ls_space, zorder=4
    )


def _diamond(ax, cx, cy, hw, hh, text, fc="#fef9e7", ec="#b7950b", lw=1.15, fs=8.2):
    pts = [(cx, cy + hh), (cx + hw, cy), (cx, cy - hh), (cx - hw, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#111111", zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", lx=None, ly=None, color="#333333", style="-|>", rad=0.0, ls="-", fs=7.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=10.5,
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=1.05, linestyle=ls, zorder=2
    )
    ax.add_patch(arr)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=fs,
                color=color, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=5)


def fig1_system_architecture():
    fig, ax = plt.subplots(figsize=(10.4, 4.7))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 4.95)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.12, 0.22), 2.98, 4.44, boxstyle="round,pad=0.05", fc="#f4f6f9", ec="#7f8c8d", ls="--", lw=0.9))
    ax.text(1.61, 4.48, "IIoT Endpoint Layer (20 UEs)", ha="center", fontsize=8.5, fontweight="bold", color="#2c3e50")

    ax.add_patch(FancyBboxPatch((3.42, 0.22), 3.86, 4.44, boxstyle="round,pad=0.05", fc="#eef7f2", ec="#2e7d32", ls="--", lw=0.9))
    ax.text(5.35, 4.48, "Unified Q-Shield & Stress Channel Layer", ha="center", fontsize=8.5, fontweight="bold", color="#1b5e20")

    ax.add_patch(FancyBboxPatch((7.60, 0.22), 3.08, 4.44, boxstyle="round,pad=0.05", fc="#fdf2e9", ec="#b9770e", ls="--", lw=0.9))
    ax.text(9.14, 4.48, "Edge Computing & Accounting", ha="center", fontsize=8.5, fontweight="bold", color="#7e5109")

    _box(ax, 0.28, 3.34, 2.66, 0.86, "Stochastic Task Arrivals\n$p=0.3$/slot, $s\\in[1,7]$\n$d\\in\\{0.197,0.297,0.397\\}$\nHard Deadline $D_{\\max}=10$", fc="#ffffff", ec="#2c5f8a", fs=7.3, ls_space=1.30)
    _box(ax, 0.28, 2.22, 2.66, 0.82, "Local UE Compute Queue\n$C_{\\mathrm{local}} = 2.6$, $P_{\\mathrm{local}} = 2.0$ W\nFIFO Service ($\\Delta t = 0.1$ s)", fc="#eaf2f8", ec="#2c5f8a", fs=7.6, ls_space=1.32)
    _box(ax, 0.28, 1.24, 2.66, 0.72, "Regime A: Finite-Battery\nMonotonic Battery Ledger\n$E_{\\mathrm{UE}}=E_{\\mathrm{loc}}+E_{\\mathrm{tx}}+E_{\\mathrm{idle}}$", fc="#e8daef", ec="#6c3483", fs=7.2, ls_space=1.30)
    _box(ax, 0.28, 0.36, 2.66, 0.72, "Regime B: EH-QECO v3 (Isolated)\n93,438 UCLM Solar Records\nCross-Regime SOC Validation", fc="#d5f5e3", ec="#1e8449", fs=7.1, ls_space=1.30)

    _box(ax, 3.60, 3.34, 3.50, 0.86, "Unified DRL Policy Backbone\nCo-Trained D3QN (Full Mode) or\nFrozen QECO D3QN-LSTM (Zero-Retrain)", fc="#d6eaf8", ec="#1f618d", fs=7.2, bold=True, ls_space=1.30)
    _box(ax, 3.60, 2.12, 3.50, 0.94, "Q-Shield Runtime Layer (0.17–0.21 ms)\nCausal FIFO Feasibility + Edge Balance +\nEnvelope/Innovation Gate + Waste Fallback", fc="#fadbd8", ec="#c0392b", fs=7.1, bold=True, ls_space=1.30)
    _box(ax, 3.60, 1.08, 3.50, 0.80, "Smart-Factory Traffic Stress Channel\n$M(t)$ from Brenner et al. $\\rightarrow\\; C_{\\mathrm{eff}} = 14 /\\!\\sqrt{M}$\n(Static Profiles + Dynamic Bursts)", fc="#fcf3cf", ec="#b7950b", fs=7.6, ls_space=1.32)
    _box(ax, 3.60, 0.36, 3.50, 0.52, "Online EWMA + Innovation: $(\\hat{C}_u(t),\\,\\bar{\\iota}_u(t))$", fc="#e8f8f5", ec="#117a65", fs=7.5, bold=True)

    _box(ax, 7.78, 3.28, 2.72, 0.92, "Edge Server 0 & Edge Server 1\n$C_{\\mathrm{edge}} = 42$, $P_{\\mathrm{edge}} = 5.0$ W\nShared Processor ($C_{\\mathrm{edge}} / m_e$)", fc="#fdebd0", ec="#b9770e", fs=7.6, ls_space=1.32)
    _box(ax, 7.78, 1.94, 2.72, 1.02, "Evaluation-Only Power-Time\nAccounting Ledger\nUE J/ep, J/Completed Task,\nWasted Energy %, Violations", fc="#ffffff", ec="#2c3e50", fs=6.9, bold=True)
    _box(ax, 7.78, 0.42, 2.72, 1.18, "Closed-Form & 10-Seed Audit\nAnalytic $C_x^*(d)\\in\\{15.18,10.07,7.53\\}$\nMatched Counterfactuals (200 ep)\n728 Verified Paired Blocks & 72h ENO", fc="#ebf5fb", ec="#2874a6", fs=6.7)

    _arrow(ax, 2.94, 3.77, 3.60, 3.77, "obs", ly=3.91)
    _arrow(ax, 5.35, 3.34, 5.35, 3.06, "$Q(s,a)$", lx=5.77)
    _arrow(ax, 3.60, 2.59, 2.94, 2.59, "$a=0$", ly=2.74)
    _arrow(ax, 5.35, 2.12, 5.35, 1.88, "$a\\in\\{1,2\\}$", lx=5.85)
    _arrow(ax, 7.10, 1.48, 7.78, 3.66, "UL TX", lx=7.42, ly=2.68)
    _arrow(ax, 5.35, 0.88, 5.35, 1.08, "", style="<|-")
    _arrow(ax, 3.60, 0.62, 3.60, 2.38, "$(\\hat{C}_u,\\bar{\\iota}_u)$", lx=3.18, ly=1.55, rad=-0.26, color="#117a65", fs=6.6)
    _arrow(ax, 9.14, 3.28, 9.14, 2.96)
    _arrow(ax, 9.14, 1.94, 9.14, 1.60)

    fig.savefig(FIG_DIR / "fig1_system_architecture.pdf")
    fig.savefig(FIG_DIR / "fig1_system_architecture.png")
    plt.close(fig)


def fig2_qshield_architecture():
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.85)
    ax.axis("off")

    # Stage background panels
    ax.add_patch(FancyBboxPatch((0.12, 2.94), 10.36, 1.82, boxstyle="round,pad=0.05", fc="#eef5fc", ec="#1f618d", ls="--", lw=0.95))
    ax.text(5.30, 4.60, "Stage 1: Offline Shield-in-the-Loop Co-Training (Primary Mode)  |  Or Zero-Retrain Legacy Backbone", ha="center", fontsize=8.2, fontweight="bold", color="#154360")

    ax.add_patch(FancyBboxPatch((0.12, 0.12), 10.36, 2.46, boxstyle="round,pad=0.05", fc="#fef9f2", ec="#b9770e", ls="--", lw=0.95))
    ax.text(0.28, 2.42, "Stage 2: Online Runtime Shielding ($O(3D_{\\max})$, 0.17–0.21 ms)", ha="left", fontsize=8.0, fontweight="bold", color="#7e5109")

    # Stage 1 boxes
    _box(ax, 0.30, 3.12, 2.65, 1.28, "Stress + EWMA Curriculum\n$C_{\\mathrm{eff}}\\in[5.5,14.5]$ + 25% EWMA\nDynamic Shifts & Noise\nSafe Exploration in $\\mathcal{F}(s_t)$", fc="#ffffff", ec="#2874a6", fs=7.1)
    _box(ax, 3.45, 3.12, 3.45, 1.28, "Shield-in-the-Loop D3QN (9-Feat.)\nReplay Stores Executed $a_u^*(t)$ & $\\mathcal{F}(s_{t+1})$\nFeasible-Masked Double-DQN Target\n$r=-E_{\\mathrm{UE}}-E_{\\mathrm{wasted}}-3.5\\mathbb{I}[\\mathrm{viol}]-0.03D$", fc="#d6eaf8", ec="#1f618d", fs=7.0, bold=True)
    _box(ax, 7.45, 3.12, 2.85, 1.28, "Zero-Retrain Fallback Mode\nFrozen Legacy QECO\n(D3QN-LSTM, 0 Updates)\nNominal Gate $\\gamma_0(C/C_{\\mathrm{nom}})^2$", fc="#ebdef0", ec="#6c3483", fs=7.0)

    # Stage 2 boxes
    _box(ax, 0.25, 1.12, 2.18, 1.12, "Pre-Step State & Rate\nTask $(s,d,D_{\\max})$, Queues\nOnline EWMA $\\hat{C}_u(t)$ &\nInnovation $\\bar{\\iota}_u(t)$", fc="#e8f8f5", ec="#117a65", fs=7.2, bold=True, ls_space=1.30)
    _box(ax, 2.74, 1.12, 2.38, 1.12, "Causal FIFO Forecaster\nSimulates $a\\in\\{0,1,2\\}$:\nFeas. $\\mathcal{F}$, $\\hat{E}(a)$, $\\hat{u}_e(a)$,\n$\\hat{E}_{\\mathrm{waste}}(a)$, $\\hat{B}(a)$", fc="#fdebd0", ec="#b9770e", fs=7.2, bold=True, ls_space=1.30)
    _box(ax, 5.42, 1.12, 2.66, 1.12, "Envelope + Innovation Gate\n$\\gamma_Q = \\gamma_{\\mathrm{in}}\\, g_{\\mathrm{env}}(\\hat{C}_u)\\, g_{\\mathrm{inn}}(\\bar{\\iota}_u)$\nIn $[5.5,14.5]$: full trust;\nOOD or burst spike: $\\gamma_Q \\rightarrow 0$", fc="#fcf3cf", ec="#b7950b", fs=7.2, bold=True, ls_space=1.32)
    _box(ax, 8.36, 1.12, 2.00, 1.12, "Shielded Action $a_u^*(t)$\nFeas.: $\\min(\\hat{E}+\\lambda_b\\hat{u}_e-\\gamma_Q\\tilde{A}_Q)$\nInfeas.: $\\min(\\hat{E}_{\\mathrm{waste}}+\\eta\\hat{B})$", fc="#d5f5e3", ec="#1e8449", fs=7.1, bold=True, ls_space=1.35)
    _box(ax, 2.25, 0.24, 6.45, 0.62, "MEC Step $\\rightarrow$ Realized TX Telemetry $(v_{t,u}, f_{t,u})$ + 100 ms Beacon $\\bar{C}(t)$ $\\rightarrow$ Update $(\\hat{C}_u, \\bar{\\iota}_u)$", fc="#e8f8f5", ec="#117a65", fs=7.1, bold=True)

    _arrow(ax, 2.95, 3.76, 3.45, 3.76)
    _arrow(ax, 5.45, 3.12, 6.55, 2.24, "$Q_{\\mathrm{co}}(s,a)$", lx=5.85, ly=2.77, color="#1f618d", fs=7.2)
    _arrow(ax, 8.65, 3.12, 7.25, 2.24, "$Q_{\\mathrm{frozen}}$ (alt.)", lx=8.42, ly=2.77, ls="--", color="#6c3483", fs=7.0)
    _arrow(ax, 2.43, 1.68, 2.74, 1.68)
    _arrow(ax, 5.12, 1.68, 5.42, 1.68)
    _arrow(ax, 8.08, 1.68, 8.36, 1.68)
    _arrow(ax, 9.36, 1.12, 8.70, 0.55, "", color="#117a65")
    _arrow(ax, 2.25, 0.55, 1.34, 1.12, "next slot", lx=1.48, ly=0.72, ls="--", color="#117a65", fs=7.0)

    fig.savefig(FIG_DIR / "fig2_qshield_architecture.pdf")
    fig.savefig(FIG_DIR / "fig2_qshield_architecture.png")
    plt.close(fig)


def fig3_qshield_flowchart():
    """Enlarged, print-legible flowchart with generous vertical separation around the decision diamond."""
    fig, ax = plt.subplots(figsize=(10.2, 6.95))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 8.0)
    ax.axis("off")

    _box(ax, 1.15, 7.16, 8.50, 0.66, "Task Arrival at UE $u$: $(s, d, D_{\\max})$, Pre-Step Queues, Capacity $\\hat{C}_u(t)$ & Innovation $\\bar{\\iota}_u(t)$", fc="#eaf2f8", ec="#2c5f8a", bold=True, fs=9.2)

    _box(ax, 0.20, 5.62, 4.85, 1.14, "1. Query DRL Policy Backbone\nCo-Trained D3QN (or Frozen QECO)\nExtract $Q(s_t, a)$ for $a \\in \\{0, 1, 2\\}$\nProposal $a_0 = \\arg\\max_a Q(s_t, a)$", fc="#d6eaf8", ec="#1f618d", fs=8.6, ls_space=1.35)
    _box(ax, 5.75, 5.62, 4.85, 1.14, "2. Causal Non-Mutating FIFO Forecast\nSimulate Local ($a=0$) & Edges ($a=1,2$)\nCompute $(\\mathrm{feas}, \\hat{E}, \\hat{u}_e, \\hat{E}_{\\mathrm{waste}}, \\hat{B})$\nBounded $O(3D_{\\max})$ (~30 loop steps)", fc="#fdebd0", ec="#b9770e", fs=8.6, ls_space=1.35)

    _diamond(ax, 5.40, 4.52, 1.85, 0.56, "Feasible Set\n$\\mathcal{F} \\neq \\emptyset$ ?", fc="#fef9e7", ec="#b7950b", fs=9.0)

    _box(ax, 0.14, 1.98, 5.02, 1.46, "3a. Envelope/Innovation-Gated Scoring\nTrust Gate: $\\gamma_Q = \\gamma_{\\mathrm{in}}\\, g_{\\mathrm{env}}(\\hat{C}_u)\\, g_{\\mathrm{inn}}(\\bar{\\iota}_u)$\nNormalize $\\tilde{A}_Q(a) \\in [0, 1]$ over $\\mathcal{F}$\n$J(a) = \\hat{E}(a) + \\lambda_{\\mathrm{bal}}\\, \\hat{u}_e(a) - \\gamma_Q\\, \\tilde{A}_Q(a)$", fc="#d5f5e3", ec="#1e8449", fs=8.8, ls_space=1.48)
    _box(ax, 0.14, 0.92, 5.02, 0.78, "4a. Select $a^* = \\arg\\min_{a \\in \\mathcal{F}} J(a)$\nRetain $a_0$ if tied; tie-break by lower $\\hat{u}_e$", fc="#eafaf1", ec="#1e8449", bold=True, fs=8.6, ls_space=1.35)

    _box(ax, 5.64, 1.98, 5.02, 1.46, "3b. Infeasible Waste-Minimization Fallback\nAll $a \\in \\{0, 1, 2\\}$ miss deadline $D_{\\max}$\nCompute pre-expiry wasted energy $\\hat{E}_{\\mathrm{waste}}(a)$\nand collateral queue-blocking slots $\\hat{B}(a)$", fc="#fadbd8", ec="#c0392b", fs=8.8, ls_space=1.48)
    _box(ax, 5.64, 0.92, 5.02, 0.78, "4b. Select $a^* = \\arg\\min_a [\\hat{E}_{\\mathrm{waste}}(a) + \\eta\\,\\hat{B}(a)]$\nPrevents burning RF joules on doomed offloads", fc="#fdedec", ec="#c0392b", bold=True, fs=8.6, ls_space=1.35)

    _box(ax, 0.45, 0.08, 9.90, 0.56, "Execute $a^*_u(t)$ in MEC $\\rightarrow$ Update Online EWMA $(\\hat{C}_u, \\bar{\\iota}_u)$ (and Replay Buffer during Co-Training)", fc="#ebdef0", ec="#6c3483", bold=True, fs=8.5)

    _arrow(ax, 4.40, 7.16, 2.62, 6.76)
    _arrow(ax, 6.40, 7.16, 8.18, 6.76)
    _arrow(ax, 2.62, 5.62, 4.55, 4.90)
    _arrow(ax, 8.18, 5.62, 6.25, 4.90)
    _arrow(ax, 3.55, 4.52, 2.65, 3.46, "Yes", lx=2.82, ly=4.18, color="#1e8449", fs=8.8)
    _arrow(ax, 7.25, 4.52, 8.15, 3.46, "No", lx=7.98, ly=4.18, color="#c0392b", fs=8.8)
    _arrow(ax, 2.65, 1.98, 2.65, 1.70, color="#1e8449")
    _arrow(ax, 8.15, 1.98, 8.15, 1.70, color="#c0392b")
    _arrow(ax, 2.65, 0.92, 4.35, 0.64)
    _arrow(ax, 8.15, 0.92, 6.45, 0.64)

    fig.savefig(FIG_DIR / "fig3_qshield_flowchart.pdf")
    fig.savefig(FIG_DIR / "fig3_qshield_flowchart.png")
    plt.close(fig)


def fig4_online_ewma_workflow(rob_data: dict):
    fig = plt.figure(figsize=(9.4, 4.85))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.70], hspace=0.38)

    ax_top = fig.add_subplot(gs[0])
    ax_top.set_xlim(0, 10)
    ax_top.set_ylim(0, 1.72)
    ax_top.axis("off")
    ax_top.set_title("(a) Decentralized Online EWMA Capacity & Innovation Estimator (Zero Oracle)", fontsize=9.3, fontweight="bold", pad=4)

    _box(ax_top, 0.08, 0.28, 1.85, 1.08, "1. Completed Slot $t$\nObserve UE TX Vol.\n$v_{t,u}$ & Active Frac. $f_{t,u}$", fc="#eaf2f8", ec="#2c5f8a", fs=7.2)
    _box(ax_top, 2.20, 0.28, 1.95, 1.08, "2. Realized Rate\nIf $f_{t,u}>0$:\n$r_{t,u}=\\frac{v_{t,u}}{f_{t,u}\\Delta t}$", fc="#fef9e7", ec="#b7950b", fs=7.2)
    _box(ax_top, 4.42, 0.28, 2.52, 1.08, "3. Asym. EWMA & Innovation\n$\\alpha_{\\downarrow}=0.50,\\;\\alpha_{\\uparrow}=0.25$\n$\\hat{C}_u\\leftarrow(1-\\alpha)\\hat{C}_u+\\alpha r_{t,u}$\n$\\bar{\\iota}_u\\leftarrow 0.6\\bar{\\iota}_u+0.4|r-\\hat{C}_u|/\\hat{C}_u$", fc="#e8f8f5", ec="#117a65", fs=6.9, bold=True)
    _box(ax_top, 7.20, 0.28, 2.72, 1.08, "4. 100 ms Beacon Sync\n10 Hz AP beacon $\\bar{C}(t)$\nblends idle UEs ($0.15\\bar{C}$)\n$\\rightarrow$ Feed $(\\hat{C}_u,\\bar{\\iota}_u)$ to Q-Shield", fc="#d5f5e3", ec="#1e8449", fs=7.0)
    _arrow(ax_top, 1.93, 0.82, 2.20, 0.82)
    _arrow(ax_top, 4.15, 0.82, 4.42, 0.82)
    _arrow(ax_top, 6.94, 0.82, 7.20, 0.82)

    ax_bot = fig.add_subplot(gs[1])
    tr = rob_data["R1_StepDrop"]["ewma_tracking_trajectory"]
    slots = np.array(tr["slots"])
    true_c = np.array(tr["true_capacity"])
    est_m = np.array(tr["estimated_capacity_mean"])
    est_s = np.array(tr["estimated_capacity_sd"])
    inn_m = np.array(tr.get("innovation_mean", np.zeros_like(slots)))
    r1_mae = rob_data["R1_StepDrop"]["Q_Shield_CoTrained_Online"]["capacity_mae"]["mean"]

    l1, = ax_bot.step(slots, true_c, where="post", color="#1f77b4", lw=1.8, label="True $C_{\\mathrm{eff}}(t)$ ($14.0 \\rightarrow 6.33 \\rightarrow 14.0$)")
    l2, = ax_bot.plot(slots, est_m, color="#d62728", lw=1.6, label=f"Online EWMA $\\hat{{C}}(t)$ (MAE = {r1_mae:.2f})")
    ax_bot.fill_between(slots, est_m - est_s, est_m + est_s, color="#d62728", alpha=0.18)
    ax_bot.axvline(35, color="#555555", ls=":", lw=0.9)
    ax_bot.axvline(75, color="#555555", ls=":", lw=0.9)
    ax_bot.text(36.2, 13.0, "Sudden Drop\n(Slot 35)", fontsize=7.3, color="#444444")
    ax_bot.text(76.2, 6.8, "Recovery\n(Slot 75)", fontsize=7.3, color="#444444")
    ax_bot.set_xlabel("Episode Time Slot $t$ ($\\Delta t = 0.1$ s)")
    ax_bot.set_ylabel("Effective Capacity (units/s)")
    ax_bot.set_title("(b) Empirical Slot-by-Slot EWMA & Innovation Tracking Under Mid-Episode Step Drop", fontsize=9.3, fontweight="bold")
    ax_bot.set_xlim(0, 109)
    ax_bot.set_ylim(5.0, 15.2)
    ax_bot.grid(True, alpha=0.3)

    ax_inn = ax_bot.twinx()
    l3, = ax_inn.plot(slots, inn_m, color="#117a65", lw=1.2, ls="--", alpha=0.85, label="Normalized Innovation $\\bar{\\iota}(t)$ (right)")
    ax_inn.set_ylabel("Normalized Innovation $\\bar{\\iota}(t)$", color="#117a65")
    ax_inn.tick_params(axis="y", labelcolor="#117a65")
    ax_inn.set_ylim(0.0, 0.95)

    ax_bot.legend(handles=[l1, l2, l3], loc="lower left", fontsize=7.0, framealpha=0.95)

    fig.savefig(FIG_DIR / "fig4_online_ewma_workflow.pdf")
    fig.savefig(FIG_DIR / "fig4_online_ewma_workflow.png")
    plt.close(fig)


def fig5_analytic_operating_region(stress_data: dict, sweep_data: dict):
    sw = sweep_data["sweep"]
    caps = [r["capacity"] for r in sw]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.75))

    ax1.plot(caps, [100 * r["Original_QECO"]["matched_full_work_saving_fraction"] for r in sw],
             "s-", color="#1f77b4", lw=1.4, markersize=4, label="Original QECO (Frozen)")
    ax1.plot(caps, [100 * r["Q_Shield_Full"]["matched_full_work_saving_fraction"] for r in sw],
             "o-", color="#d62728", lw=1.5, markersize=4, label="Q-Shield (Zero-Retrain)")
    if "matched_full_work_saving_fraction" in sw[0].get("Q_Shield_CoTrained", {}):
        ax1.plot(caps, [100 * r["Q_Shield_CoTrained"]["matched_full_work_saving_fraction"] for r in sw],
                 "P-", color="#117a65", lw=1.5, markersize=4.5, label="Q-Shield (Co-Trained)")
    ax1.axhline(0, color="black", linestyle=":", linewidth=1.0)
    ax1.axvspan(10.0673, 14.2, color="#2ca02c", alpha=0.06)
    ax1.axvspan(7.5315, 10.0673, color="#f39c12", alpha=0.08)
    ax1.axvspan(4.3, 7.5315, color="#e74c3c", alpha=0.07)
    for d_val, c_star, col in ((0.297, 10.0673, "#2ca02c"), (0.397, 7.5315, "#8e44ad")):
        ax1.axvline(c_star, color=col, linestyle="--", linewidth=1.1, label=f"Analytic $C_x^*({d_val})={c_star:.2f}$")
    ax1.invert_xaxis()
    ax1.set_xlabel("Effective Transmission Capacity $C_{\\mathrm{eff}}$ (units/s)")
    ax1.set_ylabel("Matched UE-Energy Saving (%)")
    ax1.set_title("(a) Analytic Break-Even vs. 15-Point Empirical Crossover")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=6.6)

    al_jpc = stress_data["summary"]["Normal"]["Always_Local"]["ue_energy_per_completed_task_j"]["mean"]
    ax2.axvspan(10.0673, 14.2, color="#2ca02c", alpha=0.05)
    ax2.axvspan(7.5315, 10.0673, color="#f39c12", alpha=0.07)
    ax2.axvspan(4.3, 7.5315, color="#e74c3c", alpha=0.06)
    for d_val, c_star, col in ((0.297, 10.0673, "#2ca02c"), (0.397, 7.5315, "#8e44ad")):
        ax2.axvline(c_star, color=col, linestyle="--", linewidth=1.1)

    for pol, style, col, lbl in (
        ("Original_QECO", "s--", "#1f77b4", "Original QECO (Frozen)"),
        ("Greedy_Rule", "^:", "#ff7f0e", "Greedy-Rule"),
        ("Stress_QECO", "d-.", "#2ca02c", "Stress-QECO (10-Seed)"),
        ("Q_Shield_Full", "o-", "#d62728", "Q-Shield (Zero-Retrain)"),
        ("Q_Shield_CoTrained", "P-", "#117a65", "Q-Shield (Co-Trained)"),
        ("Q_Shield_CoTrained_Online", "x-", "#9467bd", "Q-Shield (Co-Tr. EWMA)"),
    ):
        if pol in sw[0]:
            ax2.plot(caps, [r[pol]["ue_energy_per_completed_task_j"] for r in sw], style, color=col, lw=1.4, markersize=4, label=lbl)
    ax2.axhline(al_jpc, color="#666666", linestyle="--", linewidth=1.0, label=f"Always-Local ({al_jpc:.2f} J/task)")
    ax2.text(10.02, 1.94, "$C_x^*(0.297)$", fontsize=6.8, color="#1e8449", ha="left")
    ax2.text(7.48, 1.94, "$C_x^*(0.397)$", fontsize=6.8, color="#6c3483", ha="left")
    ax2.invert_xaxis()
    ax2.set_xlabel("Effective Transmission Capacity $C_{\\mathrm{eff}}$ (units/s)")
    ax2.set_ylabel("UE Energy per Completed Task (J/task)")
    ax2.set_title("(b) SLA-Adjusted Efficiency Across Capacity Sweep")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=6.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_analytic_operating_region.pdf")
    fig.savefig(FIG_DIR / "fig5_analytic_operating_region.png")
    plt.close(fig)


def fig6_static_and_dynamic_stress(dyn_data: dict, rob_data: dict):
    scenarios = [
        ("a_day1\nBurst", dyn_data["summary"]["a_day1_validation_burst"], "dyn"),
        ("s_day1\nBurst", dyn_data["summary"]["s_day1_validation_burst"], "dyn"),
        ("R1 Step Drop\n14→6.3→14", rob_data["R1_StepDrop"], "rob"),
        ("R3 Adversarial\nOsc. 4.5–14", rob_data["R3_AdversarialOsc"], "rob"),
    ]
    pols = [
        ("Original_QECO", "Original QECO", "#4c78a8"),
        ("Greedy_Oracle", "Greedy (Oracle)", "#f58518"),
        ("Stress_QECO_Oracle", "Stress-QECO (Oracle)", "#54a24b"),
        ("Q_Shield_Oracle", "Q-Shield Zero-Retrain", "#e45756"),
        ("Q_Shield_CoTrained_Oracle", "Q-Shield Co-Trained", "#117a65"),
        ("Q_Shield_CoTrained_Online", "Q-Shield Co-Tr. EWMA", "#9467bd"),
    ]
    x = np.arange(len(scenarios))
    w = 0.13

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.75))
    for i, (pk, lbl, col) in enumerate(pols):
        jpc_m, jpc_e, vl_m, vl_e = [], [], [], []
        for _, src, kind in scenarios:
            m_jpc = "ue_energy_per_completed_task_j" if kind == "dyn" else "j_per_completed"
            m_vl = "deadline_violation_fraction" if kind == "dyn" else "violation_rate"
            jpc_m.append(src[pk][m_jpc]["mean"])
            jpc_e.append(src[pk][m_jpc]["ci95"][1] - src[pk][m_jpc]["mean"])
            vl_m.append(100.0 * src[pk][m_vl]["mean"])
            vl_e.append(100.0 * (src[pk][m_vl]["ci95"][1] - src[pk][m_vl]["mean"]))
        offset = (i - (len(pols) - 1) / 2.0) * w
        ax1.bar(x + offset, jpc_m, w, yerr=jpc_e, capsize=1.8, label=lbl, color=col)
        ax2.bar(x + offset, vl_m, w, yerr=vl_e, capsize=1.8, label=lbl, color=col)

    for ax, yl, tt in (
        (ax1, "UE Energy / Completed Task (J)", "(a) Time-Varying & Unseen Stress: Energy Efficiency"),
        (ax2, "Deadline Violation Rate (%)", "(b) Time-Varying & Unseen Stress: Deadline Reliability"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels([s[0] for s in scenarios])
        ax.set_ylabel(yl)
        ax.set_title(tt)
        ax.grid(True, axis="y", alpha=0.3)
    ax1.set_ylim(0, 1.46)
    ax1.legend(loc="upper left", fontsize=6.4, ncol=2)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_static_and_dynamic_stress.pdf")
    fig.savefig(FIG_DIR / "fig6_static_and_dynamic_stress.png")
    plt.close(fig)


def fig7_baseline_comparison_10seed(stress_data: dict):
    regimes = ["Normal", "Medium", "High", "Extreme_OOD"]
    reg_labels = ["Normal\n($C=14.0$)", "Medium\n($C=8.49$)", "High\n($C=6.33$)", "Extreme OOD\n($C=4.50$)"]
    pols = [
        ("Original_QECO", "Original QECO", "#4c78a8"),
        ("Always_Local", "Always-Local", "#9e9e9e"),
        ("Greedy_Rule", "Greedy-Rule", "#f58518"),
        ("Stress_QECO", "Stress-QECO (10-Seed)", "#54a24b"),
        ("Q_Shield_Full", "Q-Shield (Zero-Retrain)", "#e45756"),
        ("Q_Shield_CoTrained", "Q-Shield (Co-Trained)", "#117a65"),
        ("Q_Shield_CoTrained_Online", "Q-Shield (Co-Tr. EWMA)", "#9467bd"),
    ]
    x = np.arange(len(regimes))
    width = 0.115

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.75))
    specs = [
        ("ue_energy_per_completed_task_j", "UE Energy / Completed Task (J)", 1.0, "(a) SLA-Adjusted Energy (J/task)"),
        ("deadline_violation_fraction", "Deadline Violation Rate (%)", 100.0, "(b) Deadline Violation Rate"),
        ("wasted_ue_energy_fraction", "Wasted UE Energy (%)", 100.0, "(c) Wasted Battery Energy on Failures"),
    ]
    for ax, (mk, yl, sc, tt) in zip(axes, specs):
        for idx, (pk, lbl, col) in enumerate(pols):
            ms = [stress_data["summary"][r][pk][mk]["mean"] * sc for r in regimes]
            es = [(stress_data["summary"][r][pk][mk]["ci95"][1] - stress_data["summary"][r][pk][mk]["mean"]) * sc for r in regimes]
            ax.bar(x + (idx - 3) * width, ms, width, yerr=es, capsize=1.6, label=lbl, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(reg_labels)
        ax.set_ylabel(yl)
        ax.set_title(tt)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=6.4, ncol=1)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_baseline_comparison_10seed.pdf")
    fig.savefig(FIG_DIR / "fig7_baseline_comparison_10seed.png")
    plt.close(fig)


def fig8_ablation_sens_robust_eh(asr_data: dict, eno_data: dict):
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.9))

    # (a) 8-Stage Unified Component Ablation Ladder (High Stress shows Co-Trained violation leap!)
    ax = axes[0, 0]
    abl = asr_data["ablation_ladder"]
    stages = abl["stage_order"]
    s_labels = ["L0\nOrig.", "L1\nFeas+E", "L2\n+Waste", "L3\n+Bal", "L3b\n+Slack", "L4\nZero-R", "L5\nCo-Tr.", "L6\n+EWMA"]
    jpc = [abl["summary"]["Medium"][s]["j_per_completed"]["mean"] for s in stages]
    vl = [100 * abl["summary"]["Medium"][s]["violation_rate"]["mean"] for s in stages]
    x = np.arange(len(stages))
    ax.bar(x - 0.17, jpc, 0.34, color="#4c78a8", label="J/Completed Task (left)")
    ax.set_ylabel("UE Energy / Completed Task (J)", color="#4c78a8")
    ax.set_xticks(x)
    ax.set_xticklabels(s_labels, fontsize=7.0)
    ax.set_ylim(0.86, 1.30)
    ax.grid(True, axis="y", alpha=0.3)
    ax_r = ax.twinx()
    ax_r.plot(x + 0.17, vl, "o-", color="#d62728", lw=1.5, markersize=4.5, label="Violations % (right)")
    ax_r.set_ylabel("Deadline Violation Rate (%)", color="#d62728")
    ax_r.set_ylim(8, 26)
    ax.set_title("(a) 8-Stage Component Ablation Ladder (Medium, 10 Seeds)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.6)

    # (b) Envelope Gate OOD Protection at Extreme-OOD (C=4.5) & High Stress
    ax = axes[0, 1]
    sens = asr_data["hyperparameter_sensitivity"]
    env_ood = sens["gamma_in_cotrained_envelope"]["Extreme_OOD"]
    ung_ood = sens["gamma_in_cotrained_ungated"]["Extreme_OOD"]
    env_hi = sens["gamma_in_cotrained_envelope"]["High"]
    xs = [r["param"] for r in env_ood]
    ax.plot(xs, [r["j_per_completed"]["mean"] for r in env_ood], "o-", color="#117a65", lw=1.6, label="Extreme OOD $C=4.5$ (Envelope Gate ON)")
    ax.plot(xs, [r["j_per_completed"]["mean"] for r in ung_ood], "s--", color="#d62728", lw=1.5, label="Extreme OOD $C=4.5$ (Ungated)")
    ax.plot(xs, [r["j_per_completed"]["mean"] for r in env_hi], "^-", color="#2c5f8a", lw=1.5, label="High Stress $C=6.33$ (In-Envelope)")
    ax.axvline(0.38, color="#555555", ls=":", lw=1.1, label="Calibrated $\\gamma_{\\mathrm{in}}=0.38$")
    ax.set_xlabel("In-Distribution Q-Weight $\\gamma_{\\mathrm{in}}$", fontsize=9.2)
    ax.set_ylabel("UE Energy / Completed Task (J/task)", fontsize=9.0)
    ax.set_title("(b) Envelope Gate OOD Protection ($\\gamma_{\\mathrm{in}}$ Sweep)", fontsize=10.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", fontsize=6.8)

    # (c) Noisy Capacity Estimation Robustness (Medium Stress, sigma = 0%..30%)
    ax = axes[1, 0]
    r2 = asr_data["robustness"]["R2_NoisyCap"]["Medium"]
    sigs = [100 * r["sigma"] for r in r2["Q_Shield_CoTrained_Noisy"]]
    for pk, lbl, style, col in (
        ("Q_Shield_CoTrained_Noisy", "Q-Shield (Co-Trained)", "P-", "#117a65"),
        ("Q_Shield_Noisy", "Q-Shield (Zero-Retrain)", "o-", "#d62728"),
        ("Greedy_Noisy", "Greedy-Rule", "^:", "#ff7f0e"),
        ("Stress_QECO_Noisy", "Stress-QECO (10-Seed)", "d-.", "#2ca02c"),
    ):
        ax.plot(sigs, [r["j_per_completed"]["mean"] for r in r2[pk]], style, color=col, lw=1.5, markersize=4.5, label=lbl)
    ax.set_xlabel("Capacity Estimation Noise Std. Dev. $\\sigma$ (%)")
    ax.set_ylabel("UE Energy / Completed Task (J/task)")
    ax.set_title("(c) Robustness to Noisy Capacity Estimates (Medium)")
    ax.set_ylim(0.940, 1.026)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=6.8, framealpha=0.95)

    # (d) EH-QECO v3 72-Hour Multi-Day Duty-Cycle ENO Boundary
    ax = axes[1, 1]
    sw_med = eno_data["sweeps"]["DayStart_Medium_QShield_2000mAh"]
    duties = [100 * r["duty_cycle"] for r in sw_med["harvest_enabled"]]
    depl_on = [72.0 if r["first_depletion_hour"] is None else r["first_depletion_hour"] for r in sw_med["harvest_enabled"]]
    depl_off = [72.0 if r["first_depletion_hour"] is None else r["first_depletion_hour"] for r in sw_med["harvest_disabled"]]
    d_star = 100.0 * eno_data["analytic_eno_duty_thresholds"]["Medium_QShield_2.318W"]
    ax.plot(duties, depl_on, "o-", color="#2ca02c", lw=1.5, label="Harvest Enabled (72h Cap = Survived)")
    ax.plot(duties, depl_off, "s--", color="#d62728", lw=1.5, label="Harvest Disabled")
    ax.axvline(d_star, color="#1f77b4", ls=":", lw=1.2, label=f"Analytic ENO $\\delta^*={d_star:.2f}\\%$")
    ax.set_xscale("log")
    ax.set_xlabel("IIoT Sensor Duty Cycle (%) [log scale]")
    ax.set_ylabel("Time to First Battery Depletion (h)")
    ax.set_title("(d) EH Branch: 72-Hour Unseen-Trace Lifetime & ENO")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=6.8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig8_ablation_sens_robust_eh.pdf")
    fig.savefig(FIG_DIR / "fig8_ablation_sens_robust_eh.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stress_data = json.loads((EVID / "unified_stress_benchmark_10seed.json").read_text(encoding="utf-8"))
    sweep_data = json.loads((EVID / "capacity_sweep_15pt.json").read_text(encoding="utf-8"))
    dyn_data = json.loads((EVID / "dynamic_traffic_trace_10seed.json").read_text(encoding="utf-8"))
    asr_data = json.loads((EVID / "qshield_ablation_sensitivity_robustness.json").read_text(encoding="utf-8"))
    eno_data = json.loads((EVID / "eh_duty_cycle_eno_72h.json").read_text(encoding="utf-8"))

    fig1_system_architecture()
    fig2_qshield_architecture()
    fig3_qshield_flowchart()
    fig4_online_ewma_workflow(asr_data["robustness"])
    fig5_analytic_operating_region(stress_data, sweep_data)
    fig6_static_and_dynamic_stress(dyn_data, asr_data["robustness"])
    fig7_baseline_comparison_10seed(stress_data)
    fig8_ablation_sens_robust_eh(asr_data, eno_data)
    print(f"Successfully generated all 8 upgraded IEEE figures (PDF + PNG) under {FIG_DIR}!")


if __name__ == "__main__":
    main()
