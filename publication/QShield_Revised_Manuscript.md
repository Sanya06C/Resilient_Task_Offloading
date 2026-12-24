# Q-Shield: Resilient IIoT Task Offloading Under Network Stress and Energy Variability

**Author:** Sanya Chavan  
**Affiliation:** Department of Information Technology, K. J. Somaiya School of Engineering, Mumbai, Maharashtra, India (`sanya.chavan@somaiya.edu`)  
**Code & Reproducibility Archive:** https://github.com/Sanya06C/Resilient_Task_Offloading

---

## Abstract

Deep reinforcement learning offloaders trained on stationary links suffer deadline collapse and battery waste under industrial congestion. We propose Q-Shield, a causal decision-time shield combining masked co-training, waste-minimizing fallback, trust gating, and EWMA capacity tracking. Across 10-seed simulation benchmarks spanning static congestion, wireless fading, and solar harvesting, Zero-Retrain achieves the lowest static UE energy per completed task ($0.6926$–$1.1808$\,J/task across Normal through Extreme-OOD tiers). Under the Medium-stress ($C=8.49$) evaluation, Co-Trained Q-Shield lowers energy to $0.9612$\,J/task and deadline violations to $10.32\%$ (versus $1.2268$\,J/task and $23.72\%$ for frozen Original QECO, and $0.9969$\,J/task and $12.66\%$ for matched unshielded Stress-QECO-Aligned), at $0.0760$\,ms mean host-CPU end-to-end inference latency (not an embedded-device benchmark).

**Index Terms:** Industrial Internet of Things, mobile edge computing, task offloading, deep reinforcement learning, safe reinforcement learning, decision-time shielding, deadline resilience, online capacity estimation, wireless PHY/MAC, energy harvesting.

---

## I. Introduction & Contribution Hierarchy

**Central Research Question:** *Can causal decision-time shielding improve the energy–deadline trade-off of IIoT task offloading under changing network and energy conditions?*

* **RQ1:** Under static capacity degradation (controlling for a legacy TX-queue accounting bug and reward parity), how does causal shielding compare against nominal DRL, stress-retrained DRL, and constraint-aware baselines?
* **RQ2:** How much does each architectural mechanism—feasibility screening, waste-minimization fallback, trust gating, and masked co-training—contribute to energy and reliability gains?
* **RQ3:** Can decentralized asymmetric EWMA capacity tracking replace oracle capacity across factory bursts, stochastic wireless fading with bounded ARQ, and beacon drops?
* **RQ4:** Does the shielding framework generalize across solar energy variability, non-ideal battery voltage sag, and larger multi-server industrial cells?

### Three-Level Contribution Hierarchy
Our novelty lies in the specific integration and joint empirical evaluation of these mechanisms under changing IIoT network and energy conditions, rather than claiming that every individual component is new:
1. **Core Contribution:** Causal decision-time shielding (**Q-Shield**) for deadline-aware, energy-efficient IIoT task offloading under non-stationary stress.
2. **Supporting Mechanisms:** Feasibility screening, waste-minimizing fallback, trust-gated $Q$-guidance, and online capacity tracking.
3. **Operating Configurations:** Co-Trained and Zero-Retrain modes.

---

## II. Method Positioning & Baseline Attribution Clarity

To avoid conflating in-environment controls with external simulators, our three constrained/shielded baselines are explicitly implemented as **in-environment adaptations inspired by** their respective literature families under identical workloads and power-time accounting:
* **CMDP-DRL (Adapted):** Primal-dual Lagrangian dual-ascent adaptation inspired by priority- and constraint-aware DRL, sharing our 9-feature MLP and stress curriculum ($\epsilon_{\mathrm{SLA}}=0.12$, $\eta_\lambda=0.25$, $\lambda_0=2.0$, $\lambda_{\max}=15.0$).
* **Lyapunov-DPP (Adapted):** Virtual deficit-queue drift-plus-penalty adaptation inspired by LyDROO ($\beta_z=4.0$, $\epsilon_{\mathrm{DPP}}=0.05$, $V_{\mathrm{lyap}}=10.0$), without wireless power transfer.
* **Binary-SafeRL (Adapted):** Minimal-interference projection adaptation inspired by safe-RL shielding, implemented atop Stress-QECO-Aligned by projecting infeasible proposals into $\mathcal{F}(s_t)$ by max-$Q$ and retaining $a_{\mathrm{nom}}$ when $\mathcal{F}(s_t)=\emptyset$.

---

## III. Multi-Edge Scalability & Statistical Interpretation

* **Explicit Multi-Edge Scope:** Stage 1's shared MLP retains **only two learned edge-action slots** (plus local execution) and does **not** use a permutation-invariant multi-edge action head. Larger-cell evaluation on 4 and 6 edge servers uses a **zero-shot top-2 least-loaded server projection** at Stage 1, whereas Stage 2 performs full causal FIFO feasibility and energy screening natively across **all** $N_{\mathrm{edge}}$ servers; this confirms practical zero-shot deployment scaling but is not equivalent to a neural policy natively learning arbitrary numbers of edge-server actions.
* **Independent Unit & Paired Effect-Size Definition:** The independent experimental units are the **$10$ independent matched random seeds** ($n=10$), not the $200$ underlying evaluation episodes ($10\text{ seeds}\times 20\text{ episodes}$); episode outcomes within each seed are aggregated to a single seed-level mean prior to testing. Paired Cohen's $d_z = \bar{\Delta}/s_{\Delta}$ is computed over paired seed differences $\Delta_i = X_{A,i} - X_{B,i}$. Because pairing cancels shared episode-to-episode workload noise, consistent structural gains yield tiny $s_{\Delta}$ and large $|d_z|$ values (e.g., $-31.56$); $d_z$ quantifies directional consistency and should always be interpreted alongside practical raw $\bar{\Delta}$, 95% CIs, and Holm-adjusted $p$-values.
* **Primary Inference & Supplementary Exploratory Multiplicity Summary:** Primary conclusions rest on practical raw effect magnitudes ($\bar{\Delta}$ in J/task and pp), $95\%$ confidence intervals, and dependence-free Holm–Bonferroni family-wise control ($p_{\mathrm{Holm}}$) within each family ($F1$ static stress: $352$; $F2$ dynamic bursts/stressors: $216$; $F3$ ablation ladder: $144$; $F4$ ideal outdoor EH: $240$; $F5$ stochastic PHY/MAC: $160$; $F6$ non-ideal battery sag: $120$). Because the pooled $1{,}232$ contrasts in $F7$ share policies, seed workloads, and correlated metrics, standard BH-FDR independence/PRDS assumptions are not formally verified across $F7$; the pooled BH-FDR counts (**$904$** sign-flip, **$894$** paired Student-$t$, **$888$** both; $16$ skewed/heavy-tailed contrasts pass sign-flip only while $6$ borderline symmetric contrasts with $|d_z|\approx 0.78\text{--}0.81$ pass paired-$t$ only due to discrete $2^{-10}$ sign-flip granularity) are therefore presented strictly as a **supplementary exploratory multiplicity analysis**, never as definitive evidence across $1{,}232$ independent hypotheses.

---

## IV. Conclusion

Across the evaluated simulation regimes, Q-Shield improves the energy–deadline trade-off by reducing energy expenditure while maintaining competitive deadline reliability. Its advantage is most pronounced under the evaluated congestion and distribution-shift conditions, although retention-based shielding and Lyapunov control achieve lower violation rates in selected high-interference or nominal-load scenarios. Complete tables, figures, and citations are provided in [QShield_Revised_IEEE.pdf](file:///D:/Resilient_Task_Offloading/publication/QShield_Revised_IEEE.pdf).
