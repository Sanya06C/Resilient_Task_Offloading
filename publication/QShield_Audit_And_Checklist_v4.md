# Prioritized Checklist, Baseline Audit, and Statistical Audit (`Q-Shield` v4 Revision)

**Audited Baseline Manuscript:** `publication/QShield_Revised_IEEE.tex` / `publication/QShield_Revised_IEEE.pdf` (preserving `QShield_Final_Submission.*` and `publication/evidence_v3/` untouched)  
**Verified Evidence Archive:** `publication/evidence_v3/` (`python publication/check_evidence_v3.py` $\to$ PASS across `1,232` paired blocks; `python -m unittest` $\to$ `27/27` tests PASS)

---

## Part 1: Baseline & Gain-Decomposition Audit (`F1`, $n=10$ Matched Seeds)

### 1.1 Static Stress Tier Summary (Authoritative Values from `unified_stress_benchmark_10seed_v3.json`)

| Policy | Normal ($14.0$) $\bar{E}_{\mathrm{comp}}$ / Viol | Medium ($8.49$) $\bar{E}_{\mathrm{comp}}$ / Viol | High ($6.33$) $\bar{E}_{\mathrm{comp}}$ / Viol | Extreme-OOD ($4.50$) $\bar{E}_{\mathrm{comp}}$ / Viol |
|---|---|---|---|---|
| `Original_QECO` (Legacy Bug) | `0.7795` / `7.24%` | `1.2268` / `23.72%` | `1.6141` / `36.65%` | `2.0042` / `46.22%` |
| `Nominal_QECO_Fixed` (**Primary Nominal DRL**) | `0.7067` / `4.09%` | `1.0492` / `14.45%` | `1.3348` / `25.36%` | `1.6305` / `34.69%` |
| `Always_Local` (`360.65 J` raw UE) | `1.2707` / `52.56%` | `1.2707` / `52.56%` | `1.2707` / `52.56%` | `1.2707` / `52.56%` |
| `Stress_QECO_Aligned` | `0.7210` / `4.45%` | `0.9969` / `12.66%` | `1.1400` / `22.39%` | `1.2623` / `33.98%` |
| `Greedy_Rule` (Oracle) | `0.7097` / `6.88%` | `0.9683` / `12.19%` | `1.1097` / `23.89%` | `1.1944` / `35.33%` |
| `Q_Shield_NoQ_Aligned` | `0.7028` / `6.46%` | `0.9502` / `10.99%` | `1.0917` / `22.77%` | `1.1810` / `34.49%` |
| `Binary_SafeRL` (Adapted) | `0.7143` / `3.61%` | `0.9912` / `11.01%` | `1.1382` / **`19.79%`** | `1.2519` / **`30.47%`** |
| `Lyapunov_DPP` (Adapted) | `0.7243` / **`3.32%`** | `1.0459` / `13.09%` | `1.2886` / `23.61%` | `1.4746` / `32.11%` |
| `CMDP_DRL` (Adapted) | `0.7362` / `5.38%` | `1.0078` / `13.03%` | `1.1576` / `21.61%` | `1.2815` / `30.85%` |
| **`Q_Shield_ZeroRetrain`** | **`0.6926`** / `4.64%` | **`0.9447`** / `10.50%` | **`1.0894`** / `22.63%` | **`1.1808`** / `34.48%` |
| **`Q_Shield_CoTrained`** | `0.6959` / `4.50%` | `0.9612` / **`10.32%`** | `1.1003` / `20.56%` | `1.1825` / `34.57%` |

### 1.2 Three-Component Performance Decomposition (`Nominal-QECO-Fixed` vs. Legacy Bug vs. Retraining vs. Shielding)

| Stage / Contrast | Normal ($\Delta\bar{E}_{\mathrm{comp}}$, $\Delta V_{\mathrm{viol}}$) | Medium ($\Delta\bar{E}_{\mathrm{comp}}$, $\Delta V_{\mathrm{viol}}$) | High ($\Delta\bar{E}_{\mathrm{comp}}$, $\Delta V_{\mathrm{viol}}$) | Extreme-OOD ($\Delta\bar{E}_{\mathrm{comp}}$, $\Delta V_{\mathrm{viol}}$) |
|---|---|---|---|---|
| **Accounting + 9-Feat Fix** (`Nominal_QECO_Fixed - Original_QECO`) | `-0.0728 J/c`, `-3.15 pp` ($p_{\mathrm{sf}}=0.00195$) | `-0.1777 J/c`, `-9.27 pp` ($p_{\mathrm{sf}}=0.00195$) | `-0.2793 J/c`, `-11.30 pp` ($p_{\mathrm{sf}}=0.00195$) | `-0.3737 J/c`, `-11.53 pp` ($p_{\mathrm{sf}}=0.00195$) |
| **Stress Curriculum** (`Stress_QECO_Aligned - Nominal_QECO_Fixed`) | `+0.0143 J/c`, `+0.36 pp` (NS: $0.127, 0.695$) | `-0.0523 J/c`, `-1.79 pp` ($p_{\mathrm{sf}}=0.00195, 0.035$) | `-0.1947 J/c`, `-2.97 pp` ($p_{\mathrm{sf}}=0.00195, 0.0059$) | `-0.3682 J/c`, `-0.71 pp` ($p_{\mathrm{sf}}=0.00195$, NS $0.598$) |
| **Decision-Time Shield** (`Q_Shield_CoTrained - Stress_QECO_Aligned`) | `-0.0251 J/c`, `+0.04 pp` ($p_{\mathrm{sf}}=0.00195$, NS $0.953$) | `-0.0357 J/c`, `-2.33 pp` ($p_{\mathrm{sf}}=0.00195, 0.00195$) | `-0.0398 J/c`, `-1.83 pp` ($p_{\mathrm{sf}}=0.00195, 0.00195$) | `-0.0798 J/c`, `+0.59 pp` ($p_{\mathrm{sf}}=0.00195$, NS $0.543$) |

**Key Reviewer Audit Finding:** Against `Original_QECO` (`1.2268 J/c` at Medium), `Nominal_QECO_Fixed` (`1.0492 J/c`) already explains `-0.1777 J/c` (**66.9%**) of the `-0.2657 J/c` reduction and `-9.27 pp` of `-13.40 pp` violation reduction via fixing the legacy TX-queue accounting bug (`MEC_Env.py:526`) and shared 9-feature architecture. Putting `Original_QECO` first in the Abstract overstated Q-Shield's algorithmic gain; `Nominal_QECO_Fixed` must serve as the primary nominal DRL comparator.

### 1.3 Incremental Value of the Learned Critic (`Q-Shield` vs. `NoQ_Aligned` and `Greedy_Rule`)

- **`Zero-Retrain - NoQ_Aligned`:** Strictly improves **both** metrics at Normal (`-0.0102 J/c, -1.83 pp`, $p_{\mathrm{sf}}=0.00195$), Medium (`-0.0055 J/c, -0.49 pp`, $p_{\mathrm{sf}}=0.00195$), and High (`-0.0022 J/c, -0.15 pp`, $p_{\mathrm{sf}}=0.00195$), and ties at Extreme-OOD (`-0.0002 J/c, -0.01 pp`, NS $p_{\mathrm{sf}}>0.23$) where the nominal trust gate decays to $\gamma_Q \approx 0.006$.
- **`Co-Trained - NoQ_Aligned`:** At Normal, saves both (`-0.0069 J/c, -1.96 pp`, $p_{\mathrm{sf}}=0.0215, 0.00195$). At Medium and High, trades slightly higher energy (`+0.0110 J/c` and `+0.0086 J/c`, $p_{\mathrm{sf}}=0.00195$) for substantial violation reductions (`-0.66 pp` Medium, `-2.22 pp` High, $p_{\mathrm{sf}}=0.00195$). At Extreme-OOD, `NoQ_Aligned` edges ahead (`+0.0016 J/c, +0.09 pp`, $p_{\mathrm{sf}}=0.00195$).
- **`Co-Trained` vs. `Zero-Retrain`:** Statistically indistinguishable at Normal (`+0.0033 J/c`, $p_{\mathrm{sf}}=0.141$; `-0.14 pp`, $p_{\mathrm{sf}}=0.594$). At Medium, Co-Trained uses `+0.0165 J/c` ($p_{\mathrm{sf}}=0.00195$) for `-0.18 pp` violations (NS $p_{\mathrm{sf}}=0.105$). At High, Co-Trained trades `+0.0108 J/c` for **`-2.07 pp` violations** ($p_{\mathrm{sf}}=0.00195$). At Extreme-OOD, `Zero-Retrain` has a negligible lead (`-0.0017 J/c, -0.10 pp`).
- **`Co-Trained` vs. `Greedy_Rule`:** Outperforms `Greedy_Rule` simultaneously on energy and violations at all four static tiers (`-0.0138 J/c, -2.38 pp` Normal; `-0.0071 J/c, -1.87 pp` Med; `-0.0095 J/c, -3.34 pp` High; `-0.0119 J/c, -0.75 pp` Ext-OOD). Why `Greedy_Rule` falls short: it lacks a learned multi-slot congestion value function, cannot anticipate downstream edge contention over $t+1,\dots,t+D_{\max}$, and lacks infeasible-action waste minimization.
- **`Always_Local` & Fig. 5 Audit:** `Always_Local` uses low raw UE energy (`360.65 J`) solely because it fails `52.56%` of tasks (`45.46%` wasted energy). In SLA-adjusted $\bar{E}_{\mathrm{comp}}$ (`1.2707 J/task`), `Q_Shield_CoTrained` beats `Always_Local` at every tier including Extreme-OOD (`-0.0882 J/c [-0.0956, -0.0808]`, `-17.99 pp`, $p_{\mathrm{sf}}=0.00195$). On `capacity_sweep_15pt_v3.json`, `Original_QECO` crosses `1.2707 J/c` near $C\approx 8.2$, `Nominal_QECO_Fixed` crosses near $C\approx 6.75$, and `Always_Local` is drawn from `unified_stress_benchmark_10seed_v3.json` (since `capacity_sweep_15pt_v3.json` did not include `Always_Local` per sweep point).

### 1.4 Static Win / Tie / Loss Matrix for `Co-Trained Q-Shield` (`n=10`, $p_{\mathrm{sf}} \le 0.05$)

- **Wins both ($\bar{E}_{\mathrm{comp}}$ and $V_{\mathrm{viol}}$):** `Original_QECO` (Med, High, Ext-OOD), `Nominal_QECO_Fixed` (Med, High, Ext-OOD), `Always_Local` (All 4 tiers), `Stress_QECO_Aligned` (Med, High), `CMDP_DRL` (Med, High), `Lyapunov_DPP` (Med, High), `Greedy_Rule` (All 4 tiers), `Binary_SafeRL` (Med), `Q_Shield_NoQ_Aligned` (Normal).
- **Split / Energy-vs-Reliability Trade-offs:**
  - vs. `Binary_SafeRL`: lower energy at Normal (`-0.0184 J/c`), High (`-0.0380 J/c`), Ext-OOD (`-0.0694 J/c`), **loss** on violations at Normal (`+0.89 pp`), High (`+0.77 pp`), Ext-OOD (`+4.11 pp`).
  - vs. `Lyapunov_DPP`: lower energy at Normal (`-0.0285 J/c`) & Ext-OOD (`-0.2920 J/c`), **loss** on violations at Normal (`+1.18 pp`) & Ext-OOD (`+2.46 pp`).
  - vs. `Zero-Retrain`: tie at Normal; trades `+0.0165`/`+0.0108 J/c` for `-2.07 pp` High-stress violation win; slight loss at Ext-OOD.

---

## Part 2: Statistical & Multiplicity Audit

1. **Holm-Bonferroni Discrepancy Resolved:** `QShield_Revised_IEEE.tex` (line 252) claimed Holm was applied across Family `F1` (`352` contrasts), whereas Table IV reported `p_Holm,sf = 0.043` (`= 22 * 0.001953125`). Inspection of `publication/check_evidence_v3.py` and `unified_stress_benchmark_10seed_v3.json` confirms Holm was actually computed **within 114 `(tier × metric)` sub-families** (`F1` has `16` sub-families of size `m = 22`; `F2`: `m = 18`; `F3`: `m = 9`; `F4`: `m = 8`; `F5`: `m = 10`; `F6`: `m = 5`).
2. **Exact Power Bound at $n=10$:** An exact two-sided paired sign-flip permutation test over $n=10$ seeds has minimum achievable $p$-value $p_{\min} = 2/2^{10} = 0.001953125$. Under Holm–Bonferroni at $\alpha = 0.05$, **no family with $m \ge 26$ contrasts can ever reject any hypothesis** ($26 \times 0.001953125 = 0.05078 > 0.05$). Hence global Holm across $F1$ ($m=352$) is algebraically impossible at $n=10$; sub-family $(m=22)$ grouping must be stated explicitly, and pre-specified **Primary Confirmatory Hypotheses** (Co-Trained & Zero-Retrain vs. Nominal-Fixed, Stress-Aligned, Greedy, No-Q, Binary-SafeRL, Lyapunov-DPP, CMDP-DRL on Medium/High $\bar{E}_{\mathrm{comp}}$ and $V_{\mathrm{viol}}$) must be separated from exploratory archive-wide checks.
3. **Pooled `F7` BH-FDR (`1,232` contrasts):** `904` sign-flip / `894` paired-$t$ / `888` intersection must move out of the main text's headline claims into a clearly labeled **Supplementary Appendix / Archive Audit**, emphasizing that correlated seed-matched blocks violate independent BH guarantees.

---

## Part 3: Branch B (`EH-QECO v3`) Code Bug & Honest Evidence Audit

1. **Code Inconsistency Found (`R_int`):** `run_physical_and_scale_validation.py:537` uses `r_int_ohm=0.30` for 16-window tight-reserve non-ideal simulation, whereas `line 666` uses **`r_int_ohm=0.15`** for the 72h ENO ideal-vs-nonideal sweep, while Manuscript Table II claims $R_{\mathrm{int}}=0.30\,\Omega$ uniformly!
2. **Controlled Ablation Missing:** Neither `eh_v3_10seed_stratified_v3.json` (B1) nor `nonideal_eh_sensitivity_v3.json` (B2) tests **`NonEH_Enabled + CoTrained_QShield`** (Q-Shield WITHOUT `EH-QECO v3`) vs. **`EH_v3 + CoTrained_QShield`**! Without this ablation, we cannot quantify whether `EH-QECO v3`'s SOC barrier helps or hurts when Q-Shield is active.
3. **Honest EH Signal Audit:**
   - Under B1 (`nominal` & `tight_reserve`), `EH_v3_Enabled` vs. `NonEH_Enabled` yields **no statistically significant energy gain** ($p_{\mathrm{sf}} \in [0.33, 0.83]$) and **significantly worse High-stress tight-reserve violations** (`+2.46 pp`, $p_{\mathrm{sf}}=0.00391$); `energy_failures = 0.0` everywhere on 10s episodes; SOC changes by $<0.1\%$; diurnal splits (`cloudy/dawn/night/sunny`) vary by $<0.25\text{ pp}$.
   - Under B2 (`tight_reserve` + sag, `R_int=0.30`), `EH_v3 + CoTrained_QShield` cuts deadline violations (`16.07%` vs `18.53%` Med; `24.24%` vs `27.70%` High) and $\bar{E}_{\mathrm{comp}}$, **but incurs MORE energy failures (`326.98` vs `287.74`) and brownouts (`3900` vs `3829`) at Medium** than unshielded `EH_v3_Enabled`, while reducing them at High (`178.55` vs `234.65`).
   - Synthetic indoor `10%` and `2%` traces yield nearly zero sustainable ENO duty cycle (`0.008%` / `0%`) over 72h.
4. **Actionable Decision Plan:** First run `NonEH_Enabled + CoTrained_QShield` (B1 & B2) + consistent `R_int = 0.30 Ohm` 72h ENO in `evidence_v4/` (Step 3). Then evaluate strictly on measured paired differences whether EH should remain as a concise, scoped cross-regime section (`Energy-Variable Regimes` qualified cleanly) OR be moved out of the title/core RQs if `NonEH + Q-Shield` dominates `EH + Q-Shield`.

---

## Part 4: Prioritized Revision & Experiment Checklist

### P0 — Must Fix (Scientific Integrity, Statistics, & Core Framing)
- [ ] **P0.1 Reframe Primary Baselines:** Make `Nominal-QECO-Fixed` the primary nominal DRL comparator in Abstract, Results, Fig. 5, Fig. 6, and Conclusions; present exact 3-part gain decomposition (Bug/Arch fix vs. Stress retraining vs. Shielding).
- [ ] **P0.2 Statistical & Holm Reconciliation:** Fix `m=22` sub-family vs. `m=352` discrepancy in Methods/Results; define Primary Confirmatory Hypotheses vs. Exploratory comparisons; explain `n=10` discrete `p_min=0.00195` Holm ceiling (`m <= 25`); move `F7` (`1,232` BH-FDR) to Appendix.
- [ ] **P0.3 Critic Value & Win/Tie/Loss Honesty:** Highlight `Q-Shield` vs. `No-Q` and `Greedy-Rule` paired CIs; print full win/tie/loss summary across tiers; replace `"dominates"`, `"decisive/decisively"`, `"clean"` where unscientific.
- [ ] **P0.4 Branch B2 `R_int=0.30` Fix & `NonEH+QShield` Ablation + Decision:** Run missing `NonEH_CoTrained_QShield` (B1 & B2) and consistent `R_int=0.30` 72h ENO; make evidence-based EH retention/scoping decision; report `min_soc`, `final_soc`, `brownouts`, `energy_failures`, diurnal windows cleanly.

### P1 — Feasible Missing Experiments & Quantitative Coverage (`publication/evidence_v4/`)
- [ ] **P1.1 Model-Mismatch Robustness Suite (`n=10` seeds):** Wrong $C_{\mathrm{edge}}$ (`±25%, ±50%`), wrong $P_{\mathrm{tx}}/P_{\mathrm{loc}}$ (`±25%`), wrong concurrency $m_e$ (`-2, -1, +1, +2, +50%`), stale queue state (`1–3` slots lag).
- [ ] **P1.2 Proxy Exponent $\alpha$ & Power-Profile Sensitivity (`n=10` seeds):** Evaluate empirical dynamic traces under $\alpha \in \{1/3, 0.5, 2/3, 1.0\}$ and Low-TX / High-TX hardware power profiles.
- [ ] **P1.3 Independent External Classical Heuristic Baseline:** Implement & evaluate a zero-shared-code EDF + link-threshold baseline across static tiers & dynamic traces.
- [ ] **P1.4 Wireless (`PHY/MAC`) & Scalability (`scale`, `arrival`, `deadline`) Uncertainty:** Extract and report SDs, paired 95% CIs, and sub-family Holm $p_{\mathrm{Holm,sf}}$ for PHY/MAC, multi-server scale, arrival (`0.20, 0.30, 0.45`), and deadline (`8, 10, 14`) tables; add multi-UE slot CPU scaling & clearly-labeled analytical MCU energy bound.

### P2 — Manuscript Polish, Definitions, References, & Reproducibility
- [ ] **P2.1 Abstract, Terminology & Duplicate-Row Cleanup:** Compact abstract anchored on `Nominal-QECO-Fixed` + `Stress-Aligned` + host-CPU qualification; define `"causal (non-anticipative)"` upfront; remove redundant static EWMA rows; define `Naive Stack`; clarify Normal residual violations & raw CSI vs EWMA PHY mismatch.
- [ ] **P2.2 Reproducibility & Citation Audit:** Add `Rahmaty` vs `Rahmati` check, exact `[Online; accessed ...]` dates on URLs (`UCLMData`, `QECOCode`, `StudyCode`), verify all 33 DOIs; create one-command `publication/reproduce_all_v4.py`, pinned `requirements_v4.txt`, dataset license/provenance table (`day2` non-bundling disclosed honestly), Threats-to-Validity section, and `v4` verification script (`check_evidence_v4.py`).
- [ ] **P2.3 Venue Assessment & Delivery Reports:** Produce realistic Scopus/Scimago-calibrated venue recommendations (excluding predatory venues, flagging simulation-only / hardware / page-limit risks), Feedback-to-Fix Tracker, Changelog, and Unresolved/Blocked Experiments list.
