# Q-Shield: Stress-Resilient Decision-Time Shielding and Zero-Oracle Capacity Tracking for Industrial IoT Task Offloading

**Author:** Sanya Chavan (Department of Information Technology, K. J. Somaiya School of Engineering, Mumbai, Maharashtra, India; `sanya.chavan@somaiya.edu`)  
**Code & Verification Repository:** `https://github.com/Sanya06C/Resilient_Task_Offloading`  
**Companion LaTeX Source:** [QShield_Final_Submission.tex](file:///D:/Resilient_Task_Offloading/publication/QShield_Final_Submission.tex)

---

## Abstract

Deep reinforcement learning (DRL) offloading controllers trained under stationary nominal channel conditions suffer severe policy collapse when deployed in congested Industrial Internet of Things (IIoT) cells: a frozen nominal multi-UE dueling double deep Q-network with LSTM (`Original QECO`) degrades from `7.24%` to `46.22%` deadline violations and from `0.7795` to `2.0042` J/task as effective uplink capacity drops from `14.0` to `4.5` units/s. Even after fixing a legacy TX-queue state assignment bug (`Nominal-QECO-Fixed`) or retraining on matched stress (`Stress-QECO-Aligned`), unshielded DRL policies remain vulnerable to deadline misses, cross-seed dispersion, and out-of-distribution (OOD) collapse. This paper presents **Q-Shield**, a two-stage decision-time safety architecture comprising: (i) **Stage 1** offline shield-in-the-loop co-training of a compact (`5,060`-parameter, `19.77` KiB `float32`) capacity-conditioned D3QN over mixed capacity stress and live causal estimation error, paired with an optional **Zero-Retrain** mode atop frozen legacy checkpoints; (ii) a **Stage 2** non-mutating causal FIFO runtime shield with a soft energy-balance objective, infeasible-task waste-minimization fallback, and capacity-envelope plus innovation gating; and (iii) a zero-oracle asymmetric EWMA uplink capacity estimator synchronized via `100` ms cell beacons. Across $n=10$ matched seeds, `21` static policies, `15` dynamic burst/step/oscillation policies, a stochastic `5.2` GHz PHY/MAC branch with bounded ARQ, an outdoor/synthetic-indoor solar energy-harvesting (EH) branch with non-ideal battery sag, and cell scales up to `60` UEs / `6` edge servers (`1,232` paired blocks under global Benjamini–Hochberg FDR), `Q-Shield (Zero-Retrain)` achieves the lowest energy per completed task across all four static tiers (`0.6926–1.1808` J/task), while `Q-Shield (Co-Trained)` cuts Medium-stress energy and violations to `0.9612` J/task and `10.32%` ($p_{\mathrm{Holm}} = 0.043$ vs. all static RL and external `CMDP-DRL`, `Lyapunov-DPP`, and `Binary-SafeRL` baselines) in `0.0760` ms mean host-CPU latency. We explicitly report regimes where baselines trade higher energy for lower violations and delineate simulation-only hardware and indoor RF/PV limitations.

---

## I. Introduction and Research Questions

Real-time Industrial Internet of Things (IIoT) deployments—including closed-loop robotic cells, automated guided vehicles (AGVs), machine-vision inspection, and predictive maintenance—increasingly rely on Multi-Access Edge Computing (MEC) to execute delay-sensitive workloads without exhausting battery-constrained field nodes. While DRL offloaders perform strongly under stationary nominal channels, operational factory floors exhibit abrupt load surges, co-channel radio interference, bursty arrivals, and control-plane packet loss.

| Method Family | Core Mechanism & Assumption | Failure Mode Under Non-Stationary IIoT Stress | Representative |
| :--- | :--- | :--- | :--- |
| Nominal Unshielded DRL | Trains on fixed $C_{\mathrm{nom}}$; outputs direct argmax action | OOD offload lock-in wastes energy on doomed transmissions (`46.22%` viol. at $C=4.5$) | `QECO` |
| Stress-Retrained DRL / CMDP | Retrains policy across capacity curriculum or Lagrangian dual-ascent penalty | No per-decision deadline guard; $10\times$ larger OOD cross-seed UE energy dispersion (`±31.91` J vs. `±3.13` J) | `CMDP-DRL` |
| Lyapunov Drift-Plus-Penalty | Online virtual deficit queues minimize weighted energy + queue drift | Myopic queuing penalty ($V_{\mathrm{lyap}}=10$) over-retains high-energy actions (`+0.0847` to `+0.2920` J/task vs. Q-Shield) | `LyDROO` / `Lyapunov-DPP` |
| Binary Shielding (Argmax Retention) | Minimal-interference LTL filter replaces infeasible $a_{\mathrm{nom}}$ with feasible max-$Q$; retains $a_{\mathrm{nom}}$ if $\mathcal{F}=\emptyset$ | Blindly executing doomed nominal offload $a_{\mathrm{nom}}$ when $\mathcal{F}=\emptyset$ drains batteries on failed transmissions | `Binary-SafeRL` |
| **Q-Shield (Proposed)** | Stage 1 masked Double-DQN co-training (or Zero-Retrain) + Stage 2 causal FIFO, waste-min fallback, envelope/innovation gating, asymmetric EWMA | Explicitly trades `+0.77–4.11` pp violations vs. `Binary-SafeRL` at extreme congestion to protect battery energy and waste | This work |

### Research Questions
- **RQ1 (Policy collapse vs. implementation artifacts):** How much of `Original QECO`'s degradation under stress is due to nominal distribution shift versus a legacy `MEC_Env.py:526` TX-queue state assignment bug, and does `Q-Shield` still provide decisive gains against bug-fixed (`Nominal-QECO-Fixed`), reward-aligned stress-retrained (`Stress-QECO-Aligned`), and external RL/Lyapunov/safety baselines?
- **RQ2 (Architectural decomposition):** What are the exact incremental contributions of causal FIFO feasibility filtering, infeasible waste-minimization fallback, soft normalized $Q$-guidance with capacity-envelope and innovation gating, and Stage 1 shield-in-the-loop co-training with feasible-set-masked Double-DQN bootstrapping?
- **RQ3 (Zero-oracle physical-layer & beacon resilience):** Can a decentralized asymmetric EWMA capacity tracker with `100` ms AP beacons replace oracle capacity without retraining overhead under bursty factory traffic, step drops, adversarial oscillations, Gaussian capacity noise, stochastic `5.2` GHz PHY/MAC fading with bounded ARQ, and beacon packet drops?
- **RQ4 (Energy harvesting, non-ideal batteries, and scalability):** How does an energy-harvesting (`EH-QECO v3`) co-extension interact with `Q-Shield` across nominal vs. tight reserves, ideal vs. non-ideal equivalent-circuit batteries ($R_{\mathrm{int}}$, voltage sag, `3.0` V cutoff, MPPT loss), synthetic indoor irradiance attenuations, and larger cells up to $(N_{\mathrm{UE}}, N_{\mathrm{edge}})=(60,6)$?

---

## II. System Model and Dual-Regime Physical Architecture

![Dual-Regime Experimental Architecture](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig1_system_architecture_v3.png)

All experiments share a discrete-slot IIoT-MEC core coupled cleanly to four strictly separated stress and energy regimes (**Branch A1/A2** and **Branch B1/B2**):

1. **Shared Discrete-Slot IIoT-MEC Core & Power-Time Ledger (`power_time_v1`):**  
   $N_{\mathrm{UE}}=20$ endpoints and $N_{\mathrm{edge}}=2$ equal-sharing edge servers (scaled to `(40,4)`, `(60,6)`, and `(40,2)`) operate over $T_{\mathrm{arr}}=100$ arrival slots plus a `10`-slot drain tail ($T=110$ slots total, $\Delta t = 0.1$ s, `11.0` s/episode, matching `Config.py`). At arrival slot $t<100$, arrival probability is $p_{\mathrm{arr}}=0.30$, task size $s_{t,u}\sim\mathcal{U}[1.0,7.0]$ simulator units ($1$ unit $= 1$ Mbit under normalized capacity), compute density $d_{t,u}\in\{0.197, 0.297, 0.397\}$ Gcycles/unit, deadline $D_{\max}=10$ slots (`1.0` s), $C_{\mathrm{loc}}=2.6$ units/s, and $C_{\mathrm{edge}}=42.0$ units/s. Configured scenario powers are $P_{\mathrm{loc}}=2.0$ W, $P_{\mathrm{tx}}=2.3$ W, $P_{\mathrm{idle}}=0.1$ W, and $P_{\mathrm{edge}}=5.0$ W. Using continuous slot service fractions $\ell_{t,u}, x_{t,u}, w_{t,u} \in [0, 1]$ and UE $u$'s edge-computation service fraction $\xi_{t,u,e}\in[0,1]$ on server $e$:
   $$E_{\mathrm{UE}} = \sum_{t=0}^{T-1}\sum_{u=0}^{N_{\mathrm{UE}}-1} \left(P_{\mathrm{loc}}\,\ell_{t,u} + P_{\mathrm{tx}}\,x_{t,u} + P_{\mathrm{idle}}\,w_{t,u}\right)\Delta t, \qquad E_{\mathrm{sys}} = E_{\mathrm{UE}} + P_{\mathrm{edge}}\Delta t \sum_{t=0}^{T-1}\sum_{e=0}^{N_{\mathrm{edge}}-1}\sum_{u=0}^{N_{\mathrm{UE}}-1}\frac{\xi_{t,u,e}}{\max(m_{t,e}, 1)}$$
   Primary metrics: **UE Energy per Completed Task** ($\bar{E}_{\mathrm{comp}} = E_{\mathrm{UE}} / N_{\mathrm{comp}}$, J/task, abbreviated J/c in compact headers), **Deadline Violation Fraction** ($V_{\mathrm{viol}} = 1 - N_{\mathrm{comp}}/N_{\mathrm{arr}}$), and **Wasted UE Energy Fraction** ($W_{\mathrm{waste}} = E_{\mathrm{waste}} / E_{\mathrm{UE}}$).

2. **Branch A1 (Macroscopic Traffic-Proxy Stress):**  
   Wired smart-factory flow-level captures (Brenner et al.) mapped via $C_{\mathrm{eff}}(M) = C_{\mathrm{nom}} \cdot \max(M^{-0.5}, 0.25)$ ($C_{\mathrm{nom}}=14.0$ units/s): **Normal** (`14.0`), **Medium** (`8.49`), **High** (`6.33`), and **Extreme-OOD** (`4.50`), plus chronological bursts (`a_day1` `759` windows, `s_day1` `1,076` windows), `R1` Step-Drop (`14.0 -> 6.33 -> 14.0`), `R2` Gaussian Capacity Noise ($\sigma\in\{0,5,10,20,30\}\%$), and `R3` Adversarial Oscillation (piecewise-constant `15`-slot / `1.5` s step oscillation cycling through `[14.0, 5.0, 11.0, 4.5, 13.0, 6.0, 14.0, 5.5]` units/s).

3. **Branch A2 (Stochastic 5.2 GHz Industrial PHY/MAC):**  
   Per-UE distances $d_u \sim \mathcal{U}[10,60]$ m, path loss $\mathrm{PL}_u = 46.8 + 28.0\log_{10}(d_u) + \xi_u$ ($\xi_u \sim \mathcal{N}(0, 4.0^2)$ dB), Rician $K=3$ dB ($d_u \le 35$ m) / Rayleigh ($K=0$) beyond, AR(1) NLOS fading $h_{t,u} = 0.85 h_{t-1,u} + \sqrt{1-0.85^2} w_{t,u}$, $P_{\mathrm{RF}}=23$ dBm, thermal noise `-104` dBm, `-85` dBm intra-cell leakage per concurrent interferer $(n_{\mathrm{tx}}-1)$, external interference $I_{\mathrm{ext}}\in\{-92, -80, -73\}$ dBm (`PHY_Normal/Medium/High`) or `a_day1`-driven (`PHY_Dynamic_Burst`), MAC contention $\eta_{\mathrm{MAC}}(n_{\mathrm{tx}}) = 1 / (1 + 0.04\max(n_{\mathrm{tx}}-4, 0))$, `7`-tier discrete MCS (`{0, 2.5, 5.0, 7.5, 10.5, 13.0, 16.0}` Mbps), logistic SINR PER outage, bounded $N_{\mathrm{ARQ}}=3$ retries, and `100` ms beacon-drop sweep $p_{\mathrm{drop}}\in[0,1.0]$.

4. **Branches B1 & B2 (Outdoor Solar EH, Non-Ideal Battery Sag, & Synthetic Indoor):**  
   **Branch B1** resamples `93,438` outdoor UCLM solar PV records (`40d` train / `13d` val / `13d` test; `16` stratified test windows) with ideal Coulomb counting ($\eta=0.95$) across **Nominal** (`2,000` mAh, `50%` SOC) and **Tight-Reserve** (`500` mAh, `15%` SOC) plus `72` h ENO boundaries. **Branch B2** (`NonIdealBatteryV3`) adds nonlinear $V_{\mathrm{OC}}(\mathrm{soc}) = 3.20 + 0.80\,\mathrm{soc} + 0.20\,\mathrm{soc}^2 - 0.15 e^{-15\,\mathrm{soc}}$, $R_{\mathrm{int}}=0.30\,\Omega$ (`0.15` nominal), $\eta_{\mathrm{MPPT}}=0.85$, quadratic load draw, $V_{\mathrm{cut}}=3.0$ V brownout cutoff, and explicitly **synthetic** indoor irradiance sensitivities ($0.10 I_{\mathrm{out}}+0.5$ mA and $0.02 I_{\mathrm{out}}+0.5$ mA).

---

## III. Q-Shield Architecture and Zero-Oracle Capacity Tracker

![Q-Shield Two-Stage Architecture](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig2_qshield_architecture_v3.png)

![Stage 2 Runtime Decision Flowchart](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig3_qshield_flowchart_v3.png)

### Analytic Energy Crossover
Comparing local execution energy $E_{\mathrm{loc}}(s,d)=P_{\mathrm{loc}} s d / C_{\mathrm{loc}}$ against transmission energy gives the transmission-only crossover $C_x^*(d) = P_{\mathrm{tx}} C_{\mathrm{loc}} / (P_{\mathrm{loc}} d)$, yielding $C_x^*(0.197) = 15.18$, $C_x^*(0.297) = 10.07$, and $C_x^*(0.397) = 7.53$ units/s. Including edge wait-idling for $m_e \ge 1$ active edge UEs gives the exact closed-form offloading crossover:
$$C_{\mathrm{offload}}^*(d, m_e) = \frac{P_{\mathrm{tx}}}{\dfrac{P_{\mathrm{loc}} d}{C_{\mathrm{loc}}} - \dfrac{P_{\mathrm{idle}} d\,m_e}{C_{\mathrm{edge}}}}.$$

### Stage 1: Shield-in-the-Loop Co-Training (or Zero-Retrain)
`ShieldedNumpyD3QN` (`9 -> 64 -> 64 -> (V:1, A:3)`, `5,060` parameters, `4,928` MACs, `19.77` KiB `float32`) trains for `250` episodes/seed ($\gamma=0.90$, Adam $\mathrm{lr}=10^{-3}$, Huber $\delta=1.0$, buffer `50,000`, batch `128`, Polyak $\tau=0.015$, grad clip `5.0`, `35` updates/ep $=8{,}750$, $\epsilon: 0.85 \to 0.05$ over `75%` of episodes) across $C\in[5.5, 14.5]$ mixed with `25%` live EWMA shifts and `2–10%` jitter, optimizing ($D_{\mathrm{tot}}$ in integer slots):
$$R_{t,u} = -E_{\mathrm{UE},t,u} - 1.0\,E_{\mathrm{waste},t,u} - 3.5\,\mathbb{I}[\text{viol}_{t,u}] - 0.03\,D_{\mathrm{tot},t,u}$$
with **feasible-set-masked Double-DQN bootstrapping** over $\mathcal{F}_{\mathrm{next}}(s_{t+1})$ (`use_feasible_mask=True`). In **Zero-Retrain** mode, Stage 1 is skipped and Stage 2 wraps frozen `20`-UE QECO D3QN-LSTM weights.

### Stage 2: Decision-Time Shielding & Zero-Oracle EWMA
1. **Causal FIFO Lookahead:** Evaluates all actions $a\in\{0,\dots,N_{\mathrm{edge}}\}$ in $O((1+N_{\mathrm{edge}})D_{\max})$ slots without mutating environment state; forms feasible set $\mathcal{F}(s_t) = \{a : D_{\mathrm{pred}}(a) \le D_{\max}\}$.
2. **Feasible Gated Scoring ($\mathcal{F}(s_t) \neq \emptyset$):** Normalizes raw $Q$-values across $\mathcal{F}$ into $\tilde{A}_Q\in[0,1]$ (`q_span > 1e-12`), gated by $\gamma_Q = \gamma_{\mathrm{in}} \cdot g_{\mathrm{cap}}(\hat{C}) \cdot g_{\mathrm{inn}}(\bar{\iota})$ with innovation gate $g_{\mathrm{inn}}(\bar{\iota}) = 1/(1 + (\bar{\iota}/0.25)^2)$ and normalized edge load $\hat{u}_e(a) = (m_e + \mathbb{I}[\text{UE } u \text{ not active on } e])/N_{\mathrm{UE}}$ ($0$ for local). For `Co-Trained` ($\gamma_{\mathrm{in}}=0.38$), $g_{\mathrm{cap}}^{\mathrm{env}}(\hat{C}) = 1$ inside `[5.5, 14.5]` and $\exp(-25.0\,\delta_{\mathrm{oob}}^2)$ outside ($\delta_{\mathrm{oob}}=(5.5-\hat{C})/5.5$ below, $(\hat{C}-14.5)/14.5$ above; yielding `0.44` at `4.5` and `0.04` at `3.5`); for `Zero-Retrain` ($\gamma_0=0.06$), $g_{\mathrm{cap}}^{\mathrm{nom}}(\hat{C}) = \min(1, \hat{C}/C_{\mathrm{nom}})^2$. Minimizes $\mathrm{Score}(a) = \hat{E}(a) + 0.06\,\hat{u}_e(a) - \gamma_Q \tilde{A}_Q(s_t,a)$ (`use_edge_tiebreak=True`, `lambda_slack=0`).
3. **Infeasible Waste-Minimization Fallback ($\mathcal{F}(s_t) = \emptyset$):** Instead of blindly retaining doomed nominal proposal $a_{\mathrm{nom}}$, selects $\arg\min_a [\hat{E}_{\mathrm{waste}}(a) + 0.04 \hat{B}(a)]$.
4. **Zero-Oracle Asymmetric EWMA + 100 ms Beacon:** Active TX UEs observe causal rate $r_{t,u} = \mathrm{clip}(v_{t,u}/(f_{t,u}\Delta t), 1.0, 28.0)$ (`f > 1e-6`), updating with $\alpha_{\downarrow}=0.50$, $\alpha_{\uparrow}=0.25$, and innovation filter $\beta_\iota=0.40$; idle UEs blend both $\hat{C}_{t,u}$ and $\bar{\iota}_{t,u}$ with `0.15` cell beacon weight (`160–320` bps).

### EH-QECO v3 Co-Extension and Q-Shield Fusion
`EH-QECO v3` (`11 -> 48 -> 48 -> (V:1, A:3)`, `3,124` params, `12.20` KiB `float32`) appends $\mathrm{soc}_{t,u}$ and instantaneous ZOH harvest current $\mathrm{clip}(I_{\mathrm{source}}(t)/200.0, 0, 1)$, trained with Lyapunov SOC-barrier reward $R^{\mathrm{EH}}_{t,u} = -w_{\mathrm{SOC}} E_{\mathrm{UE},t,u} - 4.0\,\mathbb{I}[\mathrm{viol}_{t,u}] - 15.0\,\mathbb{I}[\mathrm{efail}_{t,u}] - 0.03\,D_{\mathrm{tot},t,u}$ ($w_{\mathrm{SOC}} = 1 + 1.5(1-\mathrm{soc}_{t,u})^2$ weights $E_{\mathrm{UE}}$ alone). Under `EH-v3 + Co-Trained Q-Shield`, mean-centered Q-values are fused using $w_{\mathrm{eh}} = \mathrm{clip}(0.35 + 0.50(1-\mathrm{soc}_{t,u})^2, 0.35, 0.85)$ and $g_{\mathrm{cap}}^{\mathrm{env}}$.

![Online EWMA Workflow and R1 Empirical Tracking](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig4_online_ewma_workflow_v3.png)

---

## IV. Main Experimental Results ($n=10$ Matched Seeds)

All statistical tests use exact two-sided paired sign-flip permutations ($2^{10}=1{,}024$ perms, $p_{\mathrm{sf,min}}=0.00195$), paired $t$, Wilcoxon signed-rank, Cohen's $d_z$, within-family Holm--Bonferroni ($F1$--$F6$), and global Benjamini--Hochberg FDR ($F7$: `m = 1,232` paired blocks, `904` sign-flip rejections, verified to $<10^{-9}$).

### A. Operating-Region Crossover & Static Stress (21 Policies)

![Operating-Region Sweep](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig5_operating_region_sweep_v3.png)

![Static Stress Comparison](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig6_static_baselines_10seed_v3.png)

| Policy | Normal $\bar{E}_{\mathrm{comp}}$ (J) | Normal Viol (%) | Medium $\bar{E}_{\mathrm{comp}}$ (J) | Medium Viol (%) | High $\bar{E}_{\mathrm{comp}}$ (J) | High Viol (%) | Ext-OOD $\bar{E}_{\mathrm{comp}}$ (J) | Ext-OOD Viol (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original QECO (Frozen) | 0.7795 ± 0.0019 | 7.24 ± 0.30 | 1.2268 ± 0.0049 | 23.72 ± 0.46 | 1.6141 ± 0.0120 | 36.65 ± 0.55 | 2.0042 ± 0.0143 | 46.22 ± 0.43 |
| Nominal-QECO-Fixed | 0.7067 ± 0.0138 | 4.09 ± 1.59 | 1.0492 ± 0.0365 | 14.45 ± 1.71 | 1.3348 ± 0.0566 | 25.36 ± 1.87 | 1.6305 ± 0.0948 | 34.69 ± 2.51 |
| Always-Local | 1.2707 ± 0.0157 | 52.56 ± 0.61 | 1.2707 ± 0.0157 | 52.56 ± 0.61 | 1.2707 ± 0.0157 | 52.56 ± 0.61 | 1.2707 ± 0.0157 | 52.56 ± 0.61 |
| Fixed-Edge-0 | 1.3535 ± 0.0175 | 56.00 ± 0.53 | 2.3251 ± 0.0467 | 69.66 ± 0.66 | 3.9967 ± 0.1155 | 81.48 ± 0.53 | 7.8973 ± 0.3016 | 90.35 ± 0.36 |
| Greedy-Rule (Oracle) | 0.7097 ± 0.0024 | 6.88 ± 0.26 | 0.9683 ± 0.0029 | 12.19 ± 0.27 | 1.1097 ± 0.0032 | 23.89 ± 0.30 | 1.1944 ± 0.0084 | 35.33 ± 0.47 |
| Greedy-Rule (EWMA) | 0.7097 ± 0.0024 | 6.88 ± 0.26 | 0.9685 ± 0.0029 | 12.19 ± 0.25 | 1.1106 ± 0.0029 | 23.90 ± 0.30 | 1.1966 ± 0.0084 | 35.34 ± 0.47 |
| Baseline Selector | 0.7083 ± 0.0023 | 6.65 ± 0.30 | 0.9988 ± 0.0025 | 12.91 ± 0.20 | 1.2583 ± 0.0058 | 24.92 ± 0.41 | 1.4207 ± 0.0110 | 31.77 ± 0.47 |
| Stress-QECO (Legacy R.) | 0.7202 ± 0.0167 | 4.80 ± 1.77 | 1.0030 ± 0.0167 | 13.00 ± 1.15 | 1.1463 ± 0.0163 | 22.22 ± 1.07 | 1.2525 ± 0.0268 | 33.06 ± 2.73 |
| Stress-QECO (EWMA) | 0.7202 ± 0.0167 | 4.80 ± 1.77 | 1.0028 ± 0.0168 | 12.98 ± 1.15 | 1.1469 ± 0.0163 | 22.23 ± 1.05 | 1.2540 ± 0.0272 | 33.07 ± 2.68 |
| Stress-QECO-Aligned | 0.7210 ± 0.0188 | 4.45 ± 1.94 | 0.9969 ± 0.0131 | 12.66 ± 1.38 | 1.1400 ± 0.0133 | 22.39 ± 1.38 | 1.2623 ± 0.0280 | 33.98 ± 3.01 |
| Stress-QECO-Aligned (EWMA) | 0.7210 ± 0.0188 | 4.45 ± 1.94 | 0.9968 ± 0.0133 | 12.65 ± 1.39 | 1.1408 ± 0.0134 | 22.40 ± 1.36 | 1.2639 ± 0.0281 | 34.00 ± 2.98 |
| CMDP-DRL | 0.7362 ± 0.0318 | 5.38 ± 3.72 | 1.0078 ± 0.0126 | 13.03 ± 0.87 | 1.1576 ± 0.0196 | 21.61 ± 1.11 | 1.2815 ± 0.0395 | 30.85 ± 2.04 |
| Lyapunov-DPP | 0.7243 ± 0.0024 | **3.32 ± 0.21** | 1.0459 ± 0.0047 | 13.09 ± 0.36 | 1.2886 ± 0.0072 | 23.61 ± 0.33 | 1.4746 ± 0.0100 | 32.11 ± 0.43 |
| Binary-SafeRL | 0.7143 ± 0.0100 | 3.61 ± 0.91 | 0.9912 ± 0.0072 | 11.01 ± 0.42 | 1.1382 ± 0.0123 | **19.79 ± 0.53** | 1.2519 ± 0.0272 | **30.47 ± 1.07** |
| Q-Shield (No-Q) | 0.7042 ± 0.0021 | 6.69 ± 0.31 | 0.9524 ± 0.0039 | 11.16 ± 0.30 | 1.0932 ± 0.0033 | 22.84 ± 0.23 | 1.1818 ± 0.0074 | 34.54 ± 0.41 |
| Q-Shield (No-Q Aligned) | 0.7028 ± 0.0019 | 6.46 ± 0.26 | 0.9502 ± 0.0036 | 10.99 ± 0.28 | 1.0917 ± 0.0036 | 22.77 ± 0.25 | 1.1810 ± 0.0078 | 34.49 ± 0.42 |
| Q-Shield (Naive Stack) | 0.7046 ± 0.0042 | 6.52 ± 0.38 | 0.9493 ± 0.0024 | 10.88 ± 0.24 | 1.0934 ± 0.0035 | 22.83 ± 0.20 | 1.1821 ± 0.0075 | 34.55 ± 0.40 |
| **Q-Shield (Zero-Retrain)** | **0.6926 ± 0.0023** | 4.64 ± 0.25 | **0.9447 ± 0.0031** | 10.50 ± 0.19 | **1.0894 ± 0.0037** | 22.63 ± 0.21 | **1.1808 ± 0.0076** | 34.48 ± 0.41 |
| Q-Shield (Zero-Retrain EWMA) | 0.6926 ± 0.0023 | 4.64 ± 0.25 | 0.9449 ± 0.0031 | 10.51 ± 0.20 | 1.0903 ± 0.0034 | 22.64 ± 0.22 | 1.1827 ± 0.0075 | 34.48 ± 0.41 |
| **Q-Shield (Co-Trained)** | 0.6959 ± 0.0082 | 4.50 ± 0.86 | 0.9612 ± 0.0069 | **10.32 ± 0.34** | 1.1003 ± 0.0045 | 20.56 ± 0.41 | 1.1825 ± 0.0077 | 34.57 ± 0.40 |
| Q-Shield (Co-Trained EWMA) | 0.6959 ± 0.0082 | 4.50 ± 0.86 | 0.9614 ± 0.0069 | 10.34 ± 0.34 | 1.1010 ± 0.0042 | 20.58 ± 0.41 | 1.1845 ± 0.0077 | 34.57 ± 0.41 |

### B. Reconciled 8-Stage Ablation, Envelope OOD, and R2 Noise

![Ablation, Envelope OOD, Noise Robustness, and 72h ENO](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig8_ablation_sens_robust_v3.png)

Stage definitions: `L0` = `Original QECO`, `L1` = Feasible Energy-Only, `L2` = +Waste Fallback, `L3` = +Edge Balance ($\lambda_{\mathrm{bal}}=0.06$, equal to `Q_Shield_NoQ_Aligned`), `L3b` = +Slack ($\lambda_{\mathrm{slack}}=0.08$), `L4` = `Zero-Retrain`, `L5` = `Co-Trained`, `L6` = `Co-Trained Online EWMA`.

| Stage | Medium $\bar{E}_{\mathrm{comp}}$ (J) | Medium Viol (%) | High $\bar{E}_{\mathrm{comp}}$ (J) | High Viol (%) |
| :--- | :---: | :---: | :---: | :---: |
| `L0`: Original QECO | 1.2268 ± 0.0049 | 23.72 ± 0.46 | 1.6141 ± 0.0120 | 36.65 ± 0.55 |
| `L1`: Feas. Energy-Only | 0.9988 ± 0.0025 | 12.91 ± 0.20 | 1.2583 ± 0.0058 | 24.92 ± 0.41 |
| `L2`: +Waste Fallback | 0.9502 ± 0.0036 | 10.99 ± 0.28 | 1.0917 ± 0.0036 | 22.77 ± 0.25 |
| `L3`: +Edge Balance | 0.9502 ± 0.0036 | 10.99 ± 0.28 | 1.0917 ± 0.0036 | 22.77 ± 0.25 |
| `L3b`: +Slack ($\lambda_s=0.08$) | 0.9500 ± 0.0037 | 10.96 ± 0.23 | 1.0916 ± 0.0037 | 22.77 ± 0.25 |
| `L4`: Zero-Retrain | 0.9447 ± 0.0031 | 10.50 ± 0.19 | 1.0894 ± 0.0037 | 22.63 ± 0.21 |
| `L5`: Co-Trained | 0.9612 ± 0.0069 | 10.32 ± 0.34 | 1.1003 ± 0.0045 | 20.56 ± 0.41 |
| `L6`: Co-Trained (EWMA) | 0.9614 ± 0.0069 | 10.34 ± 0.34 | 1.1010 ± 0.0042 | 20.58 ± 0.41 |

- Incremental deltas: `L1 - L0`: `-0.2281` J/task & `-10.81` pp Med, `-0.3558` J/task & `-11.73` pp High ($p_{\mathrm{Holm,sf}}=0.0176$); `L2 - L1`: `-0.0486` J/task & `-1.92` pp Med, `-0.1666` J/task & `-2.15` pp High ($p_{\mathrm{Holm,sf}}=0.0176$); `L3 == Q_Shield_NoQ_Aligned` (`<1e-12`) and `L3 - L2 = 0.0000` (shared-server `idle_energy` captures $m_e+1$); `L3b - L3` indistinguishable ($p_{\mathrm{sf}}=0.695/0.557$); `L5 - L3`: `-0.66` pp Med & `-2.22` pp High ($p_{\mathrm{Holm,sf}}=0.0176$).
- Envelope gate OFF at $\gamma_{\mathrm{in}}=0.50$, Extreme-OOD increases energy from `1.1827` to `1.1970` J/task. Under `R2` noise ($\sigma=0\to 30\%$), Co-Trained degrades `10.32% -> 13.82%`, beating Zero-Retrain (`14.59%`), Stress-Aligned (`14.66%`), and Greedy (`16.35%`).

### C. Dynamic Smart-Factory Traces & Branch A2 PHY/MAC

![Dynamic Smart-Factory Traces](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig7_dynamic_traces_10seed_v3.png)

| Policy | `a_day1` $\bar{E}_{\mathrm{comp}}$ (J) | `a_day1` Viol (%) | `s_day1` $\bar{E}_{\mathrm{comp}}$ (J) | `s_day1` Viol (%) | `R1` $\bar{E}_{\mathrm{comp}}$ (J) | `R1` Viol (%) | `R3` $\bar{E}_{\mathrm{comp}}$ (J) | `R3` Viol (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original QECO | 1.0962 ± 0.0036 | 21.20 ± 0.35 | 0.8183 ± 0.0022 | 8.59 ± 0.42 | 1.0314 ± 0.0066 | 18.57 ± 0.55 | 1.1782 ± 0.0053 | 23.91 ± 0.40 |
| Greedy (Oracle) | 0.8744 ± 0.0032 | 16.61 ± 0.32 | 0.7453 ± 0.0032 | 7.86 ± 0.33 | 0.8519 ± 0.0032 | 13.45 ± 0.33 | 0.9387 ± 0.0037 | 17.95 ± 0.29 |
| Stress-QECO-Aligned | 0.9038 ± 0.0162 | 15.00 ± 1.85 | 0.7517 ± 0.0197 | 5.10 ± 2.01 | 0.8731 ± 0.0117 | 11.69 ± 1.49 | 0.9647 ± 0.0133 | 16.53 ± 1.42 |
| CMDP-DRL (Oracle) | 0.9204 ± 0.0229 | 14.65 ± 2.14 | 0.7642 ± 0.0270 | 5.84 ± 2.89 | 0.8898 ± 0.0191 | 12.02 ± 1.96 | 0.9771 ± 0.0182 | 16.05 ± 1.34 |
| Lyapunov-DPP (Oracle) | 0.9427 ± 0.0050 | **12.86 ± 0.41** | 0.7583 ± 0.0021 | **4.25 ± 0.20** | 0.9141 ± 0.0051 | 11.09 ± 0.42 | 0.9966 ± 0.0031 | **14.25 ± 0.26** |
| Binary-SafeRL (Oracle) | 0.8958 ± 0.0112 | 13.23 ± 0.72 | 0.7455 ± 0.0092 | 4.29 ± 0.72 | 0.8692 ± 0.0081 | **10.19 ± 0.76** | 0.9567 ± 0.0111 | 14.81 ± 0.68 |
| **Q-Shield Zero-R. (Or.)** | **0.8616 ± 0.0036** | 15.29 ± 0.46 | **0.7226 ± 0.0019** | 5.31 ± 0.20 | **0.8369 ± 0.0036** | 11.94 ± 0.43 | 0.9230 ± 0.0027 | 16.65 ± 0.31 |
| **Q-Shield Co-Tr. (Or.)** | 0.8637 ± 0.0054 | 14.76 ± 0.49 | 0.7265 ± 0.0071 | 4.86 ± 0.68 | 0.8430 ± 0.0060 | 10.98 ± 0.59 | **0.9216 ± 0.0050** | 15.84 ± 0.44 |
| Q-Shield Zero-R. (EWMA) | 0.9023 ± 0.0043 | 16.51 ± 0.39 | 0.7224 ± 0.0019 | 5.26 ± 0.24 | 0.8507 ± 0.0046 | 12.38 ± 0.45 | 0.9777 ± 0.0045 | 18.37 ± 0.28 |
| Q-Shield Co-Tr. (EWMA) | 0.9019 ± 0.0050 | 15.88 ± 0.49 | 0.7268 ± 0.0069 | 4.83 ± 0.66 | 0.8543 ± 0.0063 | 11.44 ± 0.52 | 0.9762 ± 0.0055 | 17.74 ± 0.38 |

EWMA MAE (`Co-Trained`): `0.65` (`a_day1`), `0.11` (`s_day1`), `0.28` (`R1`), `1.14` (`R3` `1.5` s steps). Relative to `Co-Trained Q-Shield`, `Lyapunov-DPP` trades `+0.071–+0.079` J/task on `a_day1`/`R1`/`R3` (`+0.0318` on `s_day1`), whereas `Binary-SafeRL` trades `+0.019–+0.035` J/task (`+0.0262` J/task on `R1`).

![Branch A2 Stochastic 5.2 GHz PHY/MAC and Beacon Drop Sweep](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig9_phy_mac_and_beacon_v3.png)

| Policy (Branch A2 PHY/MAC) | Norm J/c / Viol% / Drops | Med J/c / Viol% / Drops | High J/c / Viol% / Drops | Burst J/c / Viol% / Drops |
| :--- | :---: | :---: | :---: | :---: |
| Original QECO | 3.5938 / 79.17 / 61.2 | 3.7514 / 80.03 / 71.1 | 4.2609 / 82.42 / 103.5 | 3.8923 / 80.74 / 82.7 |
| Greedy-Rule (EWMA) | 1.1857 / 31.39 / 15.1 | 1.2075 / 34.49 / 16.0 | 1.2542 / 43.82 / 14.9 | 1.2181 / 36.41 / 17.6 |
| Stress-Aligned (EWMA) | 1.3000 / 34.80 / 26.9 | 1.3188 / 39.08 / 27.6 | 1.3493 / 45.08 / 32.0 | 1.3337 / 39.81 / 31.6 |
| CMDP-DRL (EWMA) | 1.2965 / 32.76 / 31.5 | 1.3105 / 34.43 / 35.8 | 1.3518 / 39.28 / 49.8 | 1.3287 / 36.09 / 41.3 |
| Lyapunov-DPP (EWMA) | 1.3798 / 33.04 / 29.2 | 1.3931 / 34.29 / 32.9 | 1.4239 / **37.79** / 44.4 | 1.3962 / 35.32 / 38.0 |
| Binary-SafeRL (EWMA) | 1.2988 / 33.25 / 27.0 | 1.3167 / 35.27 / 30.6 | 1.3534 / 41.38 / 36.4 | 1.3301 / 37.02 / 33.6 |
| **Q-Shield Zero-R. (EWMA)** | **1.1637** / **30.00** / 16.5 | **1.1844** / **33.37** / 18.0 | **1.2407** / 44.01 / 15.4 | **1.1963** / **35.01** / 19.9 |
| **Q-Shield Co-Tr. (EWMA)** | 1.1802 / 30.60 / 18.5 | 1.1972 / 33.48 / 19.2 | 1.2453 / 44.80 / 14.7 | 1.2092 / 35.57 / 21.4 |
| Q-Shield Co-Tr. (OraclePHY) | 1.6788 / 44.02 / 58.8 | 1.4274 / 37.41 / 20.8 | 1.2603 / 38.18 / 6.4 | 1.5008 / 41.33 / 42.3 |

Under `PHY_Normal` and `PHY_Dynamic_Burst`, EWMA beats `OraclePHY` (`18.5` and `21.4` vs. `58.8` and `42.3` ARQ drops/ep, also beating `20.8` at `PHY_Medium`). Under `100` ms beacon drops ($p_{\mathrm{drop}}\in[0,50]\%$), `PHY_Dynamic_Burst` violations hold flat (`35.57% -> 34.92%` Co-Trained; `35.01% -> 34.60%` Zero-Retrain), rising only at `100%` blackout (`48.45%` Co-Trained, `48.43%` Zero-Retrain; `46.44%` at `PHY_Medium`).

### D. Branches B1/B2 Solar EH, Non-Ideal Sag, Scalability & Footprint

![Branch B1, Branch B2, and Scalability](file:///D:/Resilient_Task_Offloading/publication/figures_v3/fig10_branch_b_and_scalability_v3.png)

| Branch / Scenario | Compared Policies (Baseline -> Q-Shield) | Baseline J/task | Q-Shield J/task | Violations (%) |
| :--- | :--- | :---: | :---: | :---: |
| B1: Nom. (2Ah, 50%) High | Non-EH / EH-v3 -> +Co-Trained Q-Shield | 1.1668 / 1.1610 | **1.1008** | 21.50 / 22.16 -> **20.51** |
| B1: Tight (0.5Ah, 15%) Med | Non-EH / EH-v3 -> +Co-Trained Q-Shield | 1.0068 / 0.9974 | **0.9643** | 12.75 / 13.91 -> **10.59** |
| B1: Tight (0.5Ah, 15%) High | Non-EH / EH-v3 -> +Co-Trained Q-Shield | 1.1668 / 1.1571 | **1.1007** | 21.50 / 23.96 -> **20.71** |
| B2: NonIdeal Outd. High | Non-EH / EH-v3 -> +Co-Trained Q-Shield | 1.1781 / 1.1641 | **1.1117** | 27.33 / 27.70 -> **24.24** |
| B2: Synth. Ind. 10% High | Non-EH / EH-v3 -> +Co-Trained Q-Shield | 1.1783 / 1.1641 | **1.1127** | 27.52 / 27.91 -> **24.46** |
| B2: Synth. Ind. 2% High | Non-EH / EH-v3 -> +Co-Trained Q-Shield | 1.1783 / 1.1640 | **1.1128** | 27.54 / 27.92 -> **24.48** |
| Scale: (40,4) Medium | Binary-SafeRL -> Q-Shield Co-Trained | 1.0133 | **0.9738** | 13.02 -> **11.57** |
| Scale: (60,6) Medium | Binary-SafeRL -> Q-Shield Co-Trained | 1.0348 | **0.9895** | 14.85 -> **13.00** |
| Scale: (40,2) Medium | Binary-SafeRL -> Q-Shield Co-Trained | 1.0889 | **1.0429** | 19.03 -> **17.83** |

- **Branch B1 & B2:** At Nominal Normal, `Non-EH Retrained` achieves `4.22%` violations vs. `5.07–5.59%` (`EH-v3 + Q-Shield`) due to conservative SOC preservation. Under non-ideal $R_{\mathrm{int}}=0.30\,\Omega$, $V_{\mathrm{cut}}=3.0$ V, $\eta_{\mathrm{MPPT}}=0.85$, 72 h ENO $\delta^*$ falls from `1.733%` to `1.418%` (Outdoor), `0.008%` (Synthetic Indoor `10%`), and `0%` (Synthetic Indoor `2%`), with `3,648–4,039` cumulative UE-slot brownouts per 5-episode window (`11,000` UE-slots).
- **Footprint & Host-CPU Latency (`N=10,000`, single thread):**

| Component / Pipeline | Params | MACs | Mem. (KiB) | Mean / p99 Latency (ms) |
| :--- | ---: | ---: | ---: | ---: |
| Co-Trained / Stress-Aligned MLP | 5,060 | 4,928 | 19.77 | 0.0117 / 0.0215 |
| EH-QECO v3 MLP | 3,124 | 3,024 | 12.20 | — |
| Original QECO (20-UE) | 57,680 | — | 225.31 | — |
| Stage 2 `QShieldSelector` | — | — | 0.50 (est.) | 0.0672 / 0.1491 |
| **Co-Trained End-to-End** | 5,060 | 4,928 | 20.27 | **0.0760** / 0.1968 |
| Zero-Retrain End-to-End | 2,884/UE | — | 11.27/UE | 0.1871 / 0.5218 |

---

## V. Limitations and References

1. **Simulation-Only & Host-CPU Timing:** Branch A2 simulates `5.2` GHz wireless PHY/MAC and ARQ, but physical HIL RF transceivers and bare-metal MCU/RTOS latency profiling were not conducted.
2. **Synthetic Indoor Irradiance:** UCLM provides outdoor PV current; Branch B2's `10%` and `2%` indoor profiles are mathematical sensitivity models rather than measured indoor factory PV traces.
3. **Uncalibrated Scenario Power Constants:** Power weights (`2.0/2.3/0.1/5.0` W) are configured scenario parameters rather than transceiver bench measurements.
4. **SOC-Weighted EH Fusion Without End-to-End Co-Training:** Branch B1/B2 combine `EH-QECO v3` with Stage 2 shielding via SOC-weighted $Q$-fusion rather than end-to-end EH co-training.
5. **Single-Hop Star Topology & Operating-Point Trade-offs:** Equal-sharing edge servers omit multi-hop mesh forwarding delays, and Q-Shield prioritizes battery preservation when $\mathcal{F}=\emptyset$; operators valuing minimum violations over energy under `PHY_High` or stationary Normal loads may prefer `Binary-SafeRL` or `Lyapunov-DPP`.

**Bibliography:** Complete 36-entry BibTeX database in [references_v2.bib](file:///D:/Resilient_Task_Offloading/publication/references_v2.bib) (`Mao2016`, `Min2019`, `Alshiekh2018`, `Kuzman2019`, `Huang2020_DROO`, `Bi2021_LyDROO`, `BenAmmar2022`, `Mei2023`, `Chen2023`, `Brenner2024`, `Wang2024_CMDP`, `QECO2025`, `UCLMData`, and all supporting IIoT-MEC citations).
