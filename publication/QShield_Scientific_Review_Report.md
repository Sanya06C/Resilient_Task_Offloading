# Scientific Review Report: Peer-Review Audit and Editorial Revision of `QShield_Final_Submission.pdf`

**Audited Baseline Manuscript:** `publication/QShield_Final_Submission.pdf` (`publication/QShield_Final_Submission.tex`, 13 pages, IEEE Transactions format)  
**Revised Deliverable:** `publication/QShield_Revised_IEEE.tex` / `publication/QShield_Revised_IEEE.pdf` / `publication/QShield_Revised_Manuscript.md`  
**Evidence Archive Audited:** `publication/evidence_v3/` (12 verified JSON artifacts; `check_evidence_v3.py` passed all 1,232 paired blocks to $<10^{-9}$)

---

## Executive Verdict on the Audited Submission

The underlying experimental program in `QShield_Final_Submission.pdf` is unusually thorough: 10 matched seeds, 21 static policies, 15 dynamic policies, an 8-stage ablation ladder, a stochastic 5.2 GHz wireless PHY/MAC branch, an outdoor/synthetic-indoor solar EH branch with an equivalent-circuit battery sag model, scalability up to $(60, 6)$, and global Benjamini–Hochberg FDR control across $m = 1{,}232$ paired blocks.

However, acting as a strict IEEE Transactions reviewer and associate editor, our audit identified **seven categories of scientific, methodological, mathematical, citation, readability, and visual-presentation weaknesses** that would draw Major Revision critiques if left unresolved. All issues were resolved in the separate revised manuscript (`QShield_Revised_IEEE.*`) without launching redundant experiments or modifying any original `QShield_Final_Submission.*` or `evidence_v3/` files.

---

## Major Issues Identified and Exact Resolutions

### 1. Over-Claimed "Safety" and Formal-Guarantee Phrasing (Severity: High)
* **Issue in `QShield_Final_Submission.pdf`:**
  * The Abstract and Sections I–IV describe Q-Shield as a *"decision-time safety architecture"* and state that *"versus CMDP-DRL, it guarantees per-slot causal feasibility filtering"* (p. 2) and avoids expending power on *"a packet guaranteed to miss its deadline"* (p. 5).
  * **Code audit (`q_shield_selector.py`):** Stage 2 performs a **deterministic single-task causal FIFO lookahead** holding future task arrivals at zero, holding active edge-server concurrency $m_e(t)$ constant across the lookahead horizon, and conditioning on the point capacity estimate $\hat{C}_{t,u}$. Consequently, a task marked feasible can still expire if subsequent arrivals or radio fading/ARQ outages degrade throughput, and a task marked infeasible can occasionally finish if competing UEs depart an edge server mid-horizon. This is **causal decision-time feasibility shielding**, not a formal safety proof (e.g., LTL automaton synthesis or control barrier functions).
* **Resolution in `QShield_Revised_IEEE.tex`:**
  * Reframed Q-Shield consistently as a **causal decision-time feasibility shielding** framework across Abstract, Introduction, Table I, and Section IV.
  * Added an explicit mathematical statement of Stage 2's frozen-concurrency, zero-future-arrival lookahead assumptions and explicitly distinguished causal feasibility screening from formal LTL/CBF safety guarantees.
  * Used this exact physical mechanism to explain *why* `Binary-SafeRL` occasionally finishes tasks flagged infeasible ($\mathcal{F}=\emptyset$) at High/Extreme-OOD congestion—trading lower violation rates for significantly higher energy per completed task and $6\times$ larger cross-seed energy dispersion.

### 2. Baseline Fairness & Implementation Disclosures (Severity: High)
* **Issue A (`Nominal-QECO-Fixed` confounding):**
  * `QShield_Final_Submission.pdf` characterizes `Nominal-QECO-Fixed` simply as *"fixing a legacy TX-queue state assignment bug"* / *"retrained at $C_{\mathrm{nom}}=14.0$ after fixing `MEC_Env.py:526`."*
  * **Code audit (`shielded_qeco_trainer.py:338–370`):** `Nominal-QECO-Fixed` is trained using `ShieldedNumpyD3QN`—the shared 9-feature dueling MLP with exact `EpisodeAccounting` queue states and the stress power-time reward $r = -E_{\mathrm{UE}} - 4.0\,\mathbb{I}[\mathrm{viol}] - 0.03\,D$—at fixed $C_{\mathrm{nom}}=14.0$, rather than retraining the legacy 20-UE TensorFlow LSTM with only line 526 patched.
  * **Resolution:** Explicitly disclosed in Sections I, IV, V-A, and VI-B that `Nominal-QECO-Fixed` pairs bug-free queue accounting with the aligned shared 9-feature MLP architecture trained solely at fixed nominal capacity $C_{\mathrm{nom}}=14.0$. Thus, `Nominal-QECO-Fixed` vs. `Original QECO` captures the combined impact of fixing the TX-queue accounting bug and adopting the bug-free 9-feature architecture, while `Nominal-QECO-Fixed` vs. `Stress-QECO-Aligned` cleanly isolates fixed-nominal training from stress-curriculum training under identical architecture and bug-free accounting.
* **Issue B (`Lyapunov-DPP` hyperparameter selection trade-off):**
  * `QShield_Final_Submission.pdf` states $V_{\mathrm{lyap}}=10.0$ was *"validated over $\{2, 5, 10, 20\}$"* without noting the Pareto trade-off observed on disjoint validation seeds (`evidence_v3/lyapunov_dpp_validation.json`).
  * **Evidence audit:** On validation seeds `{9001, 9002}`, $V_{\mathrm{lyap}}=20.0$ yielded lower Medium/High energy and violations ($1.0227$\,J/task, $12.67\%$ Medium; $1.2430$\,J/task, $23.14\%$ High) than $V_{\mathrm{lyap}}=10.0$ ($1.0475$\,J/task, $13.37\%$ Medium; $1.2895$\,J/task, $23.81\%$ High), whereas $V_{\mathrm{lyap}}=10.0$ achieved lower Normal violations ($3.63\%$ vs. $4.63\%$). Crucially, `Q-Shield (Co-Trained)` ($0.9612$\,J/task, $10.32\%$ Medium; $1.1003$\,J/task, $20.56\%$ High) substantially outperforms both settings.
  * **Resolution:** Explicitly reported this validation trade-off in Section V-A and clarified that `CMDP-DRL`, `Lyapunov-DPP`, and `Binary-SafeRL` are faithful in-environment adaptations of their respective literature families rather than verbatim external wireless-powered/vehicular simulators.
* **Issue C (Unexplained `No-Q` vs. `No-Q Aligned` discrepancy and multi-edge projection):**
  * `QShield_Final_Submission.pdf` reports `Q-Shield (No-Q)` ($0.9524$\,J/task, $11.16\%$) and `Q-Shield (No-Q Aligned)` ($0.9502$\,J/task, $10.99\%$) without explaining why two Q-free policies differ. Code audit (`run_v3_unified_experiments.py:207–210`) shows `No-Q` passes dummy proposal $a_{\mathrm{nom}}=0$ for exact tie-breaking whereas `No-Q Aligned` passes `Original QECO`'s proposal.
  * Similarly, scalability to $N_{\mathrm{edge}} \in \{4,6\}$ (`external_baselines.py:53–102`) reuses the 2-edge MLP zero-shot by projecting the two least-loaded edge servers $(e_1,e_2)$ into the 9-feature input while Stage 2 evaluates all $N_{\mathrm{edge}}$ servers.
  * **Resolution:** Documented both mechanisms cleanly in Sections IV and V-A, and noted the 2-edge projection explicitly in Limitations.

### 3. Equation–Code Mismatches (Severity: High)
Four mathematical formulas in `QShield_Final_Submission.tex` differed slightly from the verified Python implementation:
1. **Eq. (7) (Masked Double-DQN Target):** Omitted the episode-termination factor $(1 - d_t)$ present in `shielded_qeco_trainer.py:173` (`r + (1.0 - d) * gamma * q_next_target[ar, best_a]`). **Fixed** in `QShield_Revised_IEEE.tex`.
2. **Eq. (8) (Trust-Gate Formula):** Hard-coded $\gamma_{\mathrm{in}}$ in the general equation even though Zero-Retrain uses $\gamma_0 = 0.06$. **Fixed** to $\gamma_{\mathrm{base}} \in \{\gamma_{\mathrm{in}}, \gamma_0\}$ with explicit mode definitions.
3. **Eq. (12) (EWMA Innovation Filter):** Wrote $|r_{t,u} - \hat{C}_{t,u}| / \max(\hat{C}_{t,u}, 1.0)$ using the post-update estimate $\hat{C}_{t,u}$, whereas `q_shield_selector.py:113–119` computes relative innovation using the **pre-update prior** $\hat{C}_{t-1,u}$ before updating $\hat{C}_{t,u}$. **Fixed** to $\hat{C}_{t-1,u}$.
4. **Workload-Heterogeneity Nuance:** Section VI-E summarized `Q-Shield (Co-Trained)` as uniformly maintaining lowest energy and violations across arrival/deadline sweeps, omitting that under light traffic ($p_{\mathrm{arr}}=0.20$) and relaxed deadlines ($D_{\max}=14$), `Greedy-Rule` achieves slightly lower energy per task ($0.9185$ vs. $0.9259$\,J/task; $0.9081$ vs. $0.9204$\,J/task) while `Co-Trained` retains lower violations ($4.37\%$ vs. $4.91\%$; $2.76\%$ vs. $3.72\%$). **Fixed** with full quantitative disclosure.

### 4. Citation Grouping and Related-Work Accuracy (Severity: Medium)
* **Issue in `QShield_Final_Submission.tex`:**
  * Section I grouped energy-harvesting MEC papers (`Mao2016, Min2019, Mei2023, Chen2023, BenAmmar2022`) as generic stationary nominal DRL offloaders and cited general MEC offloading algorithms (`Bozorgchenani2021`–`Mali2024`) to support a claim about factory-floor radio interference and control-plane packet loss.
  * Section II cited IIoT monitoring/MEC survey papers (`Singh2025`–`Zaman2021`) to claim "strong efficiency on nominal links," and Table I cited `Wang2021_MetaRL` (a Meta-RL paper) under `Stress-Retrained DRL / CMDP`.
  * `Wang2024_CMDP` (`Augmented Intelligence of Things for Priority-Aware Task Offloading in Vehicular Edge Computing`, IEEE IoT J. 2024) was cited as the sole source for Lagrangian CMDP-DRL.
  * `QECOCode` in `references_v2.bib` lacked a year/note field, producing a stray trailing space before the period in IEEEtran bibliography formatting.
* **Resolution in `QShield_Revised_IEEE.tex` and `references_v4.bib`:**
  * Re-aligned every single citation group to match the exact topic of each paper (surveys/factory deployments vs. nominal/IIoT MEC DRL vs. EH MEC vs. adaptive/meta-RL/Lyapunov/priority-constrained methods vs. formal RL shielding vs. empirical datasets).
  * Described `CMDP-DRL` accurately as an in-environment primal-dual Lagrangian constrained DRL baseline motivated by priority- and constraint-aware MEC offloading literature, and distinguished Meta-RL adaptation from Lagrangian CMDP in Table I and Section II.
  * Fixed `QECOCode` formatting cleanly in `references_v4.bib` (preserving `references_v2.bib` untouched).

### 5. Readability, Acronym Density, and Manuscript Hygiene (Severity: Medium)
* **Issues in `QShield_Final_Submission.pdf`:**
  * Running header contained meta-editorial tag `(Revised Submission)`.
  * Abstract was ~275 words packed with ~30 numbers, 20+ parenthetical clauses, and raw code tokens (`MEC_Env.py:526`, `float32`).
  * Main prose throughout Sections I–VI contained raw filenames, line numbers, variable names, and environment flags (`MEC_Env.py:526`, `t_ue_comp`, `Config.py`, `power_time_v1`, `accounting.py`, `phy_mac_channel.py`, `NonIdealBatteryV3`, `use_feasible_mask=True`, `Q_Shield_CoTrained_OraclePHY`, `OPENBLAS_NUM_THREADS=1`), breaking IEEE archival prose style.
  * Several dense paragraphs embedded 10+ inline parenthetical statistics instead of using a structured paired-statistics summary table.
  * LaTeX compilation emitted 3 `T1/ptm/m/scit` font warnings (`\textsc` inside `\emph`), 4 `hyperref` PDF-string warnings (math/macros in section headings), 3 overfull `\hbox` warnings (Eq. 12, Table II, Table IV), and a small-caps `\texttt{float32}` spacing artifact in Table VII's caption (`F L O A T 32`).
* **Resolutions in `QShield_Revised_IEEE.tex`:**
  * Removed `(Revised Submission)` from the running header.
  * Tightened the Abstract to ~190 words of clean, fluent technical prose with zero raw filenames and minimal parentheses.
  * Replaced raw code identifiers in the main narrative with proper mathematical notation and consolidated all exact repository artifact/script mappings into a dedicated **Implementation and Reproducibility** subsection in Section V.
  * Added a concise **Paired Statistical Inference Summary Table** (Table III) reporting exact `F1` paired $\Delta\bar{E}_{\mathrm{comp}}$, 95% $t$-CIs, Cohen's $d_z$, exact sign-flip $p_{\mathrm{sf}}$, and Holm-adjusted $p_{\mathrm{Holm,sf}}$, relieving prose density.
  * Eliminated all LaTeX font warnings, `hyperref` warnings (via `\texorpdfstring`), small-caps `\texttt` glitches, and overfull boxes (verified 0 errors, 0 warnings, 0 overfull boxes in compilation log).

### 6. Visual and Typographical Defects Across All 10 Figures (Severity: High)
Visual inspection of every figure in `QShield_Final_Submission.pdf` (`figures_v3/`) uncovered concrete publication-blocking defects across all 10 figures:
* **Fig. 1:** Text overflowed the right border of the middle box (`W_waste)` clipped); raw ASCII pseudo-math (`C_eff(M)`, `eta_MAC`, `V_OC`); redundant internal title.
* **Fig. 2:** Raw ASCII pseudo-math (`9->64->64->(1,3)`, `F(s_{t+1})`, `A_tilde_Q`, `g_nom`); redundant internal title.
* **Fig. 3:** Placed in a single column (`\columnwidth`), rendering internal text at microscopic ~3.5 pt illegibility; used a rectangular decision box instead of a proper diamond; raw ASCII math.
* **Fig. 4:** Panel (a) had raw ASCII math (`alpha_down`, `iota_bar`, `C_hat <- ...`); Panel (b) legend in `lower right` **directly overlapped the blue/red tracking curves and innovation curve**.
* **Fig. 5:** Panel (a) omitted subscript `x` in $C_x^*(d)$; Panel (b) **omitted the two vertical dashed analytical break-even lines** ($C_x^*(0.297)=10.07$, $C_x^*(0.397)=7.53$).
* **Fig. 6:** Microscopic 10-item legend crammed inside Panel (a).
* **Fig. 7 (filename `fig8` in v3, mismatched numbering):** Panel (c) legend (`upper left`) crowded the `Stress-QECO-Aligned` curve at $\sigma=0$; Panel (d) lacked clear vertical ENO reference annotations.
* **Fig. 8 (filename `fig7` in v3):** 9-item legend crammed inside Panel (a).
* **Fig. 9:** Panel (a) 9-item legend **directly overlapped the tall `Original QECO` bar (`3.59 J`)**; Panel (c) title contained raw underscore (`PHY_Dynamic_Burst`).
* **Fig. 10:** Panel (b) legend (`upper left`) **directly overlapped the top of the `Outdoor 100%` error bars**.

**Resolution (`publication/generate_v4_figures.py` $\to$ `publication/figures_v4/`):**
* Rebuilt all 10 figures with uniform STIX math typography (`mathtext.fontset = "stix"`), consistent 1-to-1 filenames (`fig1_v4` through `fig10_v4`), vector PDF + 300-DPI PNG outputs, full-width `figure*` layout for Fig. 3 with a clean non-overlapping yellow decision diamond, shared top multi-column legends for Figs. 6, 8, and 9, conflict-free legend placements in Figs. 4(b), 7(c), and 10(b), aligned analytical crossover lines in Fig. 5(b), and visual verification of every single rendered image.

---

## Summary of Editorial Impact

| Audit Dimension | Status in `QShield_Final_Submission.pdf` | Status in `QShield_Revised_IEEE.pdf` |
|---|---|---|
| Safety / Guarantee Claims | Over-claimed formal guarantees in 3 places | Strictly framed as causal decision-time feasibility shielding |
| Baseline Fairness Transparency | `Nominal-QECO-Fixed` & `Lyapunov-DPP` nuances omitted | Fully disclosed with exact code/validation provenance |
| Equation–Code Fidelity | 3 minor formula discrepancies (Eqs. 7, 8, 12) | 100% line-by-line match with Python source |
| Citation Alignment | 4 misgrouped / imprecise citation clusters | Every citation matched to paper scope; BibTeX cleaned |
| Figures (10 total) | Overlaps on Figs. 1, 4, 9, 10; illegible Fig. 3; missing Fig. 5(b) lines | All 10 rebuilt in `figures_v4/` & visually verified overlap-free |
| LaTeX Hygiene | 3 font warnings, 4 hyperref warnings, 3 overfull boxes | 0 errors, 0 warnings, 0 overfull `\hbox` boxes |
