# Q-Shield: Resilient IIoT Task Offloading Under Network Stress via Non-Anticipative Decision-Time Shielding

**Author:** Sanya Chavan (Department of Information Technology, K. J. Somaiya School of Engineering, Mumbai, Maharashtra, India; e-mail: `sanya.chavan@somaiya.edu`)  
**Repository:** [https://github.com/Sanya06C/Resilient_Task_Offloading](https://github.com/Sanya06C/Resilient_Task_Offloading)  
**Compiled IEEE PDF:** [QShield_Manuscript_v4.pdf](file:///D:/Resilient_Task_Offloading/publication/QShield_Manuscript_v4.pdf) | **Supplementary Audit:** [QShield_Supplementary_Stats_v4.md](file:///D:/Resilient_Task_Offloading/publication/QShield_Supplementary_Stats_v4.md)

---

## Abstract
Deep reinforcement learning (DRL) task offloaders trained on stationary links waste transmit energy and miss deadlines when industrial network capacity compresses. We present **Q-Shield**, a non-anticipative decision-time feasibility-screening and waste-minimization fallback framework for resilient IIoT task offloading, optionally augmented with trust-gated learned critic guidance and decentralized asymmetric EWMA capacity tracking. Across 10-seed simulation benchmarks spanning static congestion, factory bursts, stochastic 5.2 GHz fading, model mismatches, and multi-server scaling, decision-time screening and fallback drive the majority of congestion gains, while optional masked Double-DQN co-training refines multi-slot High-stress and stale-queue reliability. At Medium stress ($C=8.49$), Co-Trained Q-Shield reduces UE energy per completed task to **0.9612 J/task** and deadline violations to **10.32%** (versus **1.0492 J/task** and **14.45%** for primary nominal baseline `Nominal-QECO-Fixed`, **0.9969 J/task** and **12.66%** for matched unshielded `Stress-QECO-Aligned`, and **1.3046 J/task** and **31.63%** for classical `EDF-Crossover`), while Zero-Retrain mode achieves the lowest static energy (**0.6926–1.1808 J/task**) without retraining. Mean host-CPU end-to-end inference latency is **0.0760 ms** per Co-Trained arrival (not measured MCU silicon).

**Index Terms:** Industrial Internet of Things, mobile edge computing, task offloading, deep reinforcement learning, safe reinforcement learning, decision-time shielding, non-anticipative feasibility screening, deadline resilience, online capacity estimation, wireless PHY/MAC.

---

## I. Introduction
Industrial Internet of Things (IIoT) facilities depend on latency-sensitive edge intelligence [1]–[3]. Under stationary links, DRL offloaders [9]–[12] achieve strong energy-delay efficiency. Factory floors, however, experience abrupt capacity compression [13]–[15], causing unshielded DRL policies to continue offloading past the energy break-even point and waste radio battery on expired packets. Myopic heuristics or binary minimal-interference shields [16] that retain nominal offload proposals when no feasible route exists still expend RF power on doomed offloads, while priority-aware [17], online-adaptive [18], and meta-RL [19] schemes lack non-anticipative per-arrival feasibility filtering, and Lyapunov DPP [20] stabilizes queues at elevated transmit energy.

### Central Research Question & Sub-Questions
*Overarching Question:* **Can non-anticipative decision-time shielding improve the energy–deadline trade-off of IIoT task offloading under network stress and model uncertainty?**
- **RQ1:** Isolating legacy transmit-queue accounting bugs from algorithmic gains, how does Q-Shield compare against primary fixed-nominal DRL (`Nominal-QECO-Fixed`), stress-retrained DRL, constrained/safe baselines, and an independent classical `EDF-Crossover` heuristic?
- **RQ2:** How much incremental value does each component—feasibility screening, waste-minimization fallback, trust gating, and masked co-training—add over unguided shielding (`Q-Shield No-Q`) and `Greedy-Rule`?
- **RQ3:** How resilient is zero-oracle asymmetric EWMA tracking to dynamic factory bursts, stochastic 5.2 GHz fading with bounded ARQ, beacon drops, traffic-proxy compression assumptions, and model-parameter or stale-queue mismatches?
- **RQ4:** How do Q-Shield's two modes generalize across arrival rates, deadline tightness, device hardware power profiles, and multi-server cells under host-CPU timing constraints?

### Contributions
We do not claim individual novelty of FIFO lookahead, asymmetric EWMA, or dueling Q-networks, nor formal worst-case safety proofs or universal baseline superiority. Rather, Stage 2 screening and waste-minimization fallback account for most of the congestion improvement, whereas learned critic guidance adds modest refinement. Our contribution is their **integration, baseline isolation, and audited statistical evaluation**:
1. **Core Contribution:** Non-anticipative Stage 2 decision-time feasibility screening and infeasible-task waste-minimization fallback preventing expired-packet RF energy burn without future lookahead.
2. **Optional Critic Guidance & Online Tracking:** Trust gating supporting **Zero-Retrain** legacy wrapping or masked Double-DQN **Co-Trained** multi-slot High-stress and stale-queue refinement, paired with asymmetric EWMA capacity tracking.
3. **Audited Statistical & Trade-Off Validation:** Three-stage gain decomposition (`Nominal-QECO-Fixed` vs. legacy), pre-specified $m=20$ confirmatory testing separated from exploratory contrasts, direct critic-vs-greedy isolation, mismatch/PHY/scalability validation, and full disclosure of regimes where `Binary-SafeRL`, `Lyapunov-DPP`, or `Greedy-Rule` excel. (Solar EH is a scoped null exploratory extension in Section VI-G.)

---

## II. Related Work and Novelty Positioning
Existing methods fall into stationary/episodic DRL [9]–[12], [14]–[15], [18]–[19], [21]–[28], constrained RL / Lyapunov DPP / minimal-interference shielding [16]–[17], [20], and long-horizon EH offloading [29]–[33].

| Method Family | Core Mechanism & Assumption | Limitation Under Non-Stationary IIoT Stress | Representative |
|---|---|---|---|
| **Nominal Unshielded DRL** | Fixed nominal channel; direct argmax action | OOD offload lock-in wastes RF power on expired tasks | QECO [9], DROO [10] |
| **Priority-/Rate-Adaptive DRL** | Constraint penalties or online rate updates | Lacks per-arrival non-anticipative queue lookahead | Inspired by [17], [18] |
| **Meta-RL Adaptation** | Adapts parameters across changing tasks/episodes | Requires multi-step adaptation before recovering | Meta-RL [19] |
| **Lyapunov DPP** | Virtual deficit queues balance energy vs. drift | Sustains costly RF transmissions under heavy stress | Inspired by LyDROO [20] |
| **Minimal-Interference Shield** | Replaces unsafe actions; retains nominal on empty $\mathcal{F}$ | Retaining doomed offload wastes battery | Shielding concept [16] |
| **Q-Shield (Proposed)** | Non-anticipative FIFO screening & waste-min fallback + trust gate, EWMA, and optional masked/Zero-Retrain critic | Trades `+4.11 pp` Extreme-OOD (`34.57%` vs. `30.47%`) and `+0.77 pp` High violations vs. `Binary-SafeRL` to cut energy; Stage 1 uses top-2 projection | This work |

---

## III. System Model and Dual-Regime Stress Architecture
![Dual-regime system architecture](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig1_system_architecture_v4.png)

- **Power-Time Energy Ledger (Eqs. 1–2):** All policies are scored identically over continuous active service fractions ($\ell_{t,u}, x_{t,u}, w_{t,u}, \xi_{t,u,e}$):
  $$E_{\mathrm{UE}} = \sum_{t=0}^{T-1}\sum_{u=0}^{N_{\mathrm{UE}}-1}\bigl(P_{\mathrm{loc}}\ell_{t,u} + P_{\mathrm{tx}}x_{t,u} + P_{\mathrm{idle}}w_{t,u}\bigr)\Delta t$$
  Raw $E_{\mathrm{UE}}$ can reward degenerate dropping (`Always-Local` spends `360.65 J` because `52.56%` of tasks expire), so we evaluate SLA-adjusted $\bar{E}_{\mathrm{comp}} = E_{\mathrm{UE}}/N_{\mathrm{comp}}$, violation rate $V_{\mathrm{viol}}$, and wasted fraction $W_{\mathrm{waste}}$.
- **Branch A1 (Traffic-Proxy Stress):** $C_{\mathrm{eff}}(M) = C_{\mathrm{nom}}\max(M^{-\alpha}, 0.25)$ (default $\alpha=0.50$, swept $[1/3, 1.0]$) from wired factory validation captures (`a_day1`, `s_day1` [13], raw `day2` unbundled) plus synthetic `R1`, `R2`, `R3` stressors.
- **Branch A2 (5.2 GHz Wireless PHY/MAC):** Log-distance path loss + shadowing, AR(1) Rician/Rayleigh fading, concurrent TX leakage, external interference $I_{\mathrm{ext}}\in\{-92,-80,-73\}\,$dBm, MAC contention $\eta_{\mathrm{MAC}}$, 7-tier MCS, $N_{\mathrm{ARQ}}=3$, and AP beacon drops.

---

## IV. Q-Shield Design and Theoretical Analysis

### A. Analytic Break-Even Regions
Transmission break-even $C_x^*(d) = P_{\mathrm{tx}} C_{\mathrm{loc}} / (P_{\mathrm{loc}} d)$ yields **15.18**, **10.07**, and **7.53 units/s** across $d\in\{0.197, 0.297, 0.397\}$, and exact offloading crossover accounting for idle wait is:
$$C_{\mathrm{offload}}^*(d,m_e) = \frac{P_{\mathrm{tx}}}{\frac{P_{\mathrm{loc}}d}{C_{\mathrm{loc}}} - \frac{P_{\mathrm{idle}}d\,m_e}{C_{\mathrm{edge}}}}.$$

### B. Unified Two-Stage Architecture
![Q-Shield Architecture](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig2_qshield_architecture_v4.png)
![Stage 2 Decision Flowchart](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig3_qshield_flowchart_v4.png)

1. **Stage 1:** Co-Trained mode optimizes a shared $5{,}060$-param ($4{,}928$ MACs) Dueling MLP over $C\in[5.5,14.5]$ inside live Stage 2 shielding with $R_{t,u} = -E_{\mathrm{UE},t,u} - E_{\mathrm{waste},t,u} - 3.5\,\mathbb{I}[\mathrm{viol}_{t,u}] - 0.03\,D_{\mathrm{tot},t,u}$ and feasible-set-masked Double-DQN targets. Zero-Retrain mode wraps frozen legacy checkpoints. Multi-server scaling uses zero-shot top-2 Stage 1 projection paired with native all-server Stage 2 screening.
2. **Stage 2 & EWMA Tracking:** Non-anticipative $O((1+N_{\mathrm{edge}})D_{\max})$ FIFO lookahead builds $\mathcal{F}(s_t)=\{a:D_{\mathrm{pred}}(a)\le D_{\max}\}$. Feasible scoring minimizes $\hat{E}(a) + \lambda_{\mathrm{bal}}\hat{u}_e(a) - \gamma_Q \tilde{A}_Q(s_t,a)$ where $\gamma_Q = \gamma_{\mathrm{base}} g_{\mathrm{cap}}(\hat{C}_{t,u}) g_{\mathrm{inn}}(\bar{\iota}_{t,u})$ (Gaussian tail outside $[5.5,14.5]$ in Co-Trained; nominal squared ratio in Zero-Retrain). When $\mathcal{F}=\emptyset$, fallback minimizes $\hat{E}_{\mathrm{waste}}(a) + \lambda_{\mathrm{blk}}\hat{B}(a)$. Asymmetric EWMA ($\alpha_\downarrow=0.50, \alpha_\uparrow=0.25$) tracks realized TX rate with $100\,$ms drop-resilient AP beacons (`15%` idle blend).

![Online EWMA Workflow](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig4_online_ewma_workflow_v4.png)

---

## V. Experimental Setup & Statistical Protocol
- **Seeds & Disjoint Budgets:** Validation tuning used seeds `{9001, 9002}`; testing used 10 matched seeds `{1101, 2202, ..., 9909, 1010}` ($\times 20$ ep/seed primary; $\times 10$ ep/seed sweeps/mismatch).
- **Primary vs. Legacy & Adapted Baselines:** `Nominal-QECO-Fixed` is our primary nominal DRL comparator; `Original QECO` serves as legacy reference (`MEC_Env.py:526` TX-queue bug); `EDF-Crossover` provides a zero-shared-code classical baseline; `CMDP-DRL`, `Lyapunov-DPP`, and `Binary-SafeRL` (sharing $\mathcal{F}(s_t)$ with nominal retention fallback) are **adapted in-environment implementations** inspired by [16]–[18], [20] rather than exact author-code reproductions.
- **Confirmatory ($m=20$) vs. Full $352$-Contrast $F1$ Scope (`n=10`):** Minimum exact two-sided sign-flip $p$-value is $p_{\min}=2/1{,}024=0.001953$, algebraically capping any Holm family rejecting at $\alpha=0.05$ to $m \le 25$. Full pooled $F1$ (`352` contrasts) yields $\min p_{\mathrm{Holm,352,sf}} = 0.6875$ (`0/352` rejections; parametric-$t$ rejects `216/352`). We therefore pre-specify a compact **Primary Confirmatory Family ($m_{\mathrm{conf}}=20$)** (`Co-Trained` vs. `{Nominal-QECO-Fixed, Stress-QECO-Aligned, Greedy-Rule, Binary-SafeRL, Q-Shield No-Q Aligned}` across `{Medium, High} × {E_comp, V_viol}`), where all `20/20` tests reject at `p_Holm,20,sf = 0.0391`. All other tests—including learned critic vs. greedy isolation, `Normal`, `Extreme-OOD`, `EDF-Crossover`, dynamic, PHY/MAC, mismatch, scalability, and `F7` (`1,232` contrasts BH-FDR: `904` sign-flip, `894` paired-$t$, `888` both)—are strictly **Exploratory** ([QShield_Supplementary_Stats_v4.md](file:///D:/Resilient_Task_Offloading/publication/QShield_Supplementary_Stats_v4.md)).

---

## VI. Experimental Results

### A. Analytic Crossover & Always-Local Audit
![Operating Region Sweep](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig5_operating_region_sweep_v4.png)
Empirical offloading savings cross zero near $C_x^*(0.297)=10.07$ and $C_x^*(0.397)=7.53$. Primary nominal baseline `Nominal-QECO-Fixed` exceeds the `1.2707 J/task` `Always-Local` SLA-adjusted floor below $C \approx 6.75$, whereas both Q-Shield modes stay strictly below `1.19 J/task` through $C=4.50$.

### B. Static Stress, Three-Stage Decomposition & Win/Tie/Loss Audit (RQ1)
![Static Stress Comparison](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig6_static_baselines_10seed_v4.png)

| Policy | Normal (14.0) $\bar{E}$ / Viol | Medium (8.49) $\bar{E}$ / Viol | High (6.33) $\bar{E}$ / Viol | Extreme-OOD (4.50) $\bar{E}$ / Viol |
|---|---|---|---|---|
| `Original QECO` (Legacy) | `0.7795±0.0019` / `7.24±0.30` | `1.2268±0.0049` / `23.72±0.46` | `1.6141±0.0120` / `36.65±0.55` | `2.0042±0.0143` / `46.22±0.43` |
| **`Nominal-QECO-Fixed`** | `0.7067±0.0138` / `4.09±1.59` | `1.0492±0.0365` / `14.45±1.71` | `1.3348±0.0566` / `25.36±1.87` | `1.6305±0.0948` / `34.69±2.51` |
| `Always-Local` (`360.65 J`) | `1.2707±0.0157` / `52.56±0.61` | `1.2707±0.0157` / `52.56±0.61` | `1.2707±0.0157` / `52.56±0.61` | `1.2707±0.0157` / `52.56±0.61` |
| `EDF-Crossover` (Classical) | `0.8506±0.0031` / `15.01±0.37` | `1.3046±0.0091` / `31.63±0.57` | `1.4734±0.0091` / `36.19±0.44` | `1.5911±0.0095` / `41.10±0.41` |
| `Greedy-Rule` (Oracle) | `0.7097±0.0024` / `6.88±0.26` | `0.9683±0.0029` / `12.19±0.27` | `1.1097±0.0032` / `23.89±0.30` | `1.1944±0.0084` / `35.33±0.47` |
| `Stress-QECO-Aligned` | `0.7210±0.0188` / `4.45±1.94` | `0.9969±0.0131` / `12.66±1.38` | `1.1400±0.0133` / `22.39±1.38` | `1.2623±0.0280` / `33.98±3.01` |
| `CMDP-DRL` (Adapted) | `0.7362±0.0318` / `5.38±3.72` | `1.0078±0.0126` / `13.03±0.87` | `1.1576±0.0196` / `21.61±1.11` | `1.2815±0.0395` / `30.85±2.04` |
| `Lyapunov-DPP` (Adapted) | `0.7243±0.0024` / **`3.32±0.21`** | `1.0459±0.0047` / `13.09±0.36` | `1.2886±0.0072` / `23.61±0.33` | `1.4746±0.0100` / `32.11±0.43` |
| `Binary-SafeRL` (Adapted) | `0.7143±0.0100` / `3.61±0.91` | `0.9912±0.0072` / `11.01±0.42` | `1.1382±0.0123` / **`19.79±0.53`** | `1.2519±0.0272` / **`30.47±1.07`** |
| `Q-Shield (No-Q Al.)` | `0.7028±0.0019` / `6.46±0.26` | `0.9502±0.0036` / `10.99±0.28` | `1.0917±0.0036` / `22.77±0.25` | `1.1810±0.0078` / `34.49±0.42` |
| **`Q-Shield (Zero-Retr.)`** | **`0.6926±0.0023`** / `4.64±0.25` | **`0.9447±0.0031`** / `10.50±0.19` | **`1.0894±0.0037`** / `22.63±0.21` | **`1.1808±0.0076`** / `34.48±0.41` |
| **`Q-Shield (Co-Trained)`** | `0.6959±0.0082` / `4.50±0.86` | `0.9612±0.0069` / **`10.32±0.34`** | `1.1003±0.0045` / `20.56±0.41` | `1.1825±0.0077` / `34.57±0.40` |

- **Decomposition & Win/Tie/Loss Record:** Bug+Arch fix (`-0.1777 J/c`, `-9.27 pp` Med), Stress curriculum (`-0.0523 J/c`, `-1.79 pp` Med; `-0.1947 J/c`, `-2.97 pp` High), and Stage 2 shielding (`-0.0357 J/c`, `-2.33 pp` Med; `-0.0398 J/c`, `-1.83 pp` High). Co-Trained meets all `20/20` pre-specified $m=20$ confirmatory tests (`p_Holm,20,sf = 0.0391`). At **Extreme-OOD** ($C=4.50$), Q-Shield deliberately trades **`+4.11 pp`** (`[+3.46, +4.76]`) higher violations (`34.57%` vs. `Binary-SafeRL 30.47%`) for `-0.0694 J/c` lower energy (`1.1825` vs. `1.2519 J/c`).

### C. What Does the Learned Critic Add Beyond Feasibility Screening?
- **1. Stage 2 Screening + Fallback vs. Unshielded DRL / Oracle Greedy:** Even with identical 1-step FIFO lookahead and **oracle ground-truth $C_{\mathrm{eff}}(t)$**, `Greedy-Rule (Oracle)` omits Stage 2 edge balancing, $\mathcal{F}=\emptyset$ waste-min fallback, and $Q$ tie-breaking, leaving `Zero-Retrain` ahead across all four static tiers (`-0.0136` to `-0.0236 J/c`, `-0.85` to `-2.24 pp`, $p_{\mathrm{Holm,14}}=0.0273$).
- **2. Learned $Q$-Guidance vs. Same Shield Without $Q$ (`No-Q`):** `Zero-Retrain - No-Q = -0.0077 J/c, -0.66 pp` Med ($p_{\mathrm{Holm,14}}=0.0273$), confirming modest critic refinement atop Stage 2. Under non-anticipative online tracking, `Co-Trained (EWMA)` also outperforms `Greedy (EWMA)` across Static Normal--Extreme-OOD and bursts (`-0.0071` to `-0.0190 J/c`, `-1.86` to `-3.33 pp` Med/High; Med energy raw `p_sf = 0.01562 -> p_Holm,14 = 0.0312`).
- **3. Online Co-Training vs. Frozen `Zero-Retrain`:** Co-training offers zero Normal gain ($p=0.594$), trades `+0.0165 J/c` at Medium (`-0.18 pp`, $p_{\mathrm{Holm,14}}=0.2109$), and earns its keep under High stress (`-2.07 pp` vs. `Zero-Retrain`, `-3.33 pp` vs. `Greedy EWMA`) and High 3-slot stale telemetry (`-9.16 pp` vs. `Zero-Retrain`), while `Greedy-Rule` saves slight energy on light arrivals ($p_{\mathrm{arr}}=0.20$) or relaxed deadlines ($D_{\max}=14$).

### D. Ablation, OOD Gating & Mismatch Robustness (RQ2–RQ3)
![Ablation and Robustness](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig7_ablation_sens_robust_v4.png)
Under $3$-slot (`300 ms`) stale queues at High stress, `Co-Trained` (`29.04%`, `1.1633 J/c`) cuts violations by `-9.16 pp [-9.83, -8.50]` (`-0.0410 J/c`) vs. `Zero-Retrain` (`38.20%`) and `-9.85 pp [-10.54, -9.16]` vs. `Greedy` (`38.89%`), while `Binary-SafeRL` retains fewer High violations (`28.10%`, $\Delta V = +0.94\,$pp $p=0.0488$) at `+0.0506 J/c` higher energy.

### E. Dynamic Traces, 5.2 GHz PHY/MAC & Proxy Sensitivity (RQ3)
![Dynamic Factory Traces](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig8_dynamic_traces_10seed_v4.png)
![Wireless PHY/MAC Evaluation](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig9_phy_mac_and_beacon_v4.png)
Zero-Retrain and Co-Trained EWMA set the lowest energy frontier across all four dynamic traces (`0.7224–0.9777 J/c`) and PHY interference levels (`1.1637–1.2453 J/c`). Raw CSI triggers synchronized ARQ bursts (`58.8` vs. `18.5` drops Normal), while EWMA violations stay flat through `50%` beacon loss and rankings remain invariant across $\alpha\in[1/3,1.0]$. Simulation results do not establish real-world hardware RF performance.

### F. Hardware Power Sensitivity, Scalability & Host-CPU Timing (RQ4)
![Proxy, Power, Scalability](file:///D:/Resilient_Task_Offloading/publication/figures_v4plus/fig10_proxy_power_scalability_v4.png)
Co-Trained adapts to `Low-TX` (`0.8169±0.007 J/c`, `12.32±0.51%`) and scales from `(20,2)` (`0.9612±0.007 J/c`, `10.32±0.34%`) to `(40,4)` (`0.9738 J/c`, `11.57%`) and `(60,6)` (`0.9895 J/c`, `13.00%`) via Stage 1 top-2 projection paired with native Stage 2 screening. Host-CPU slot latency scales from `1.286 ms` (`3.234 ms` p99) on `(20,2)` to `13.506 ms` (`20.659 ms` p99) on `(60,6)`; analytical Cortex-M4 bounds (not measured silicon) estimate `0.234 ms` and `3.52 uJ`/decision.

### G. Exploratory Energy-Harvesting Extension (Scoped Null Result)
Solar EH is **not** a core contribution of this paper. Controlled 10-seed testing (`eh_qshield_controlled_ablation_v4.json`) across 16 stratified windows on 13 unseen UCLM days tracked battery-level metrics (`final_soc`, `min_soc`, brownouts, energy failures, 72 h depletion) and confirmed standalone `Non-EH Co-Trained Q-Shield` outperformed `EH-v3 + Q-Shield` across tight-reserve and $R_{\mathrm{int}}=0.30\,\Omega$ battery sag regimes (`0.9816` vs. `0.9859 J/c`, `15.75%` vs. `16.07%` Med Outdoor violations $p_{\mathrm{sf}}=0.0488$, `311.7` vs. `327.0` energy failures, `3,879.1` vs. `3,900.3` brownouts, identical `0.080%` min SOC), while synthetic indoor 72 h ENO duty thresholds collapsed below `0.008%`. Harvesting-aware long-horizon offloading remains future work.

---

## VII. Threats to Validity & VIII. Conclusion
Key validity boundaries include: (1) simulation-only validation and host-CPU profiling (analytical MCU bound only); (2) wired smart-factory proxy traffic (`day2` unbundled); (3) sensitivity of crossover capacities to inherited power weights and synthetic indoor solar traces; (4) $+8.4\,$pp High-stress impact under `300 ms` stale queue telemetry; (5) Stage 1 fixed 3-action zero-shot top-2 projection for $N_{\mathrm{edge}}>2$; and (6) empirical non-anticipative shielding rather than formal LTL zero-violation guarantees, with exact sign-flip Holm confirmation bounded to pre-specified families of $m\le 25$ at $n=10$. Stage 2 screening and fallback drive most of the congestion gains, with `Zero-Retrain` minimizing static energy (`0.6926–1.1808 J/c`), `Co-Trained` refining High-stress and stale-queue reliability, and `Binary-SafeRL` / `Lyapunov-DPP` retaining violation advantages in selected Extreme-OOD and PHY scenarios at higher energy cost.
