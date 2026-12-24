# Q-Shield v4 Supplementary Statistical Audit, Exploratory Archive, and Scoped Extensions

This supplement consolidates complete audited evidence tables supporting [QShield_Manuscript_v4.pdf](file:///D:/Resilient_Task_Offloading/publication/QShield_Manuscript_v4.pdf) and [QShield_Audit_And_Checklist_v4.md](file:///D:/Resilient_Task_Offloading/publication/QShield_Audit_And_Checklist_v4.md). All values come directly from `publication/evidence_v3/*.json` and `publication/evidence_v4/*.json` (`check_evidence_v4.py`).

---

## 1. Multiplicity Framework & Exact `n=10` Holm–Bonferroni Power Bound

### 1.1 Experimental Unit & Effect Size Definition
- **Independent Experimental Unit:** Matched workload seed ($n=10$ distinct seeds: $\{1101, 2202, 3303, 4404, 5505, 6606, 7707, 8808, 9909, 1010\}$; EH Branch B seeds $\{101, \dots, 1010\}$), never individual episodes (`20` episodes/seed averaged first into one seed-level scalar; `10` episodes/seed for sweeps/mismatch).
- **Exact Two-Sided Sign-Flip Permutation Test:** Across $n=10$ paired seed differences $\Delta_i = X_{A,i} - X_{B,i}$, all $2^{10}=1{,}024$ sign permutations yield discrete minimum achievable two-sided $p$-value $p_{\min} = 2 / 1{,}024 = 0.001953125$.
- **Why Holm Is Scoped to Confirmatory $m_{\mathrm{conf}}=20$ (Not Full $352$-Contrast $F1$):** Under Holm–Bonferroni step-down control at $\alpha = 0.05$, the strongest rank requires $m \cdot p_{\min} \le 0.05 \implies m_{\max} = \lfloor 0.05 / 0.001953125 \rfloor = 25$ (strictly a finite-sample $n=10$ permutation resolution limit, not evidence of null effects). Auditing the full pooled $F1$ archive (`4 tiers × 4 metrics × 22 contrasts = 352` tests in `recompute_v4_stats.py`) yields **`min p_Holm,352,sf = 352 × 0.001953125 = 0.6875`** (**`0 / 352` sign-flip rejections**; parametric-$t$ Holm rejects `216 / 352` under normality). Rather than treating $m=22$ tier$\times$metric sub-families as full-$F1$ confirmatory proof, the revised manuscript pre-specifies one compact **Primary Confirmatory Family ($m_{\mathrm{conf}}=20$)** testing `Co-Trained Q-Shield` against the five essential comparators (`Nominal-QECO-Fixed`, `Stress-QECO-Aligned`, `Greedy-Rule`, `Binary-SafeRL`, `Q-Shield No-Q Aligned`) across `{Medium, High} × {E_comp, V_viol}` (`20 / 20` pass at `p_Holm,20,sf = 0.0391`). Because `18/20` tests attain `p_sf = 0.001953`, their step-down multiplier `20 × 0.001953 = 0.0391` monotonically clamps ranks 19 (`High Binary-SafeRL V_viol`, raw `p_sf = 0.00586`) and 20 (`Medium Greedy E_comp`, raw `p_sf = 0.01367`) up to `0.0391`. Both Table V (`generated_table5_v4.tex`) and Table VI (`generated_table6_v4.tex`) are auto-generated directly from `recomputed_stats_v4.json`, exposing raw `p_sf` alongside step-down `p_Holm` on both metrics across the `Static (m=14)`, `Dynamic (m=6)`, and `PHY/MAC (m=12)` exploratory sub-families (e.g., `Medium Co-Trained EWMA vs Greedy EWMA` energy gives raw `0.01562 -> p_Holm,14 = 0.0312`). All remaining contrasts—including `Zero-Retrain vs. Greedy-Rule`, `Normal`, `Extreme-OOD`, `EDF-Crossover`, `CMDP-DRL`, `Lyapunov-DPP`, dynamic, PHY/MAC, mismatch, scalability, and the correlated `F7` BH-FDR archive—are strictly **Exploratory** (`recomputed_stats_v4.json`).
- **Standardized Paired Effect Size ($d_z$):** Defined as $d_z = \bar{\Delta} / s_{\Delta}$. Large $|d_z|$ values (e.g., $-29.40$ against `EDF-Crossover` or $-33.10$ against `Always-Local`) reflect deterministic common-random-number workload matching across seeds rather than independent samples and must be read alongside raw $\bar{\Delta}$ and Student-$t$ $95\%$ CIs.

### 1.2 Exploratory Pooled `F7` BH-FDR Archive Audit (`global_fdr_summary.json`)
- **Total Contrasts in Pooled Archive (`F7`):** `m = 1,232` correlated contrasts sharing policies, seeds, and scenarios (which violate strict independence assumptions of Benjamini–Hochberg). Treated strictly as an exploratory archive audit, not primary confirmatory evidence:
  - **Exact Sign-Flip BH-FDR ($q \le 0.05$):** `904 / 1,232` (`73.38%`)
  - **Paired Student-$t$ BH-FDR ($q \le 0.05$):** `894 / 1,232` (`72.56%`)
  - **Conjunction (Both Tests Significant Under BH-FDR):** `888 / 1,232` (`72.08%`)
  - **Gap Explanation:** The `10`-block difference (`904` vs. `894`) occurs on low-variance bounded contrasts where the parametric $t$-tail differs slightly from discrete `1/1024` sign-flip granularity near the BH step-up boundary.

---

## 2. Scoped Solar Energy-Harvesting Extension (`EH-QECO v3` vs. `Non-EH Q-Shield`)

### 2.1 Audit Resolution: `r_int` Consistency Fix
A code audit revealed that `run_physical_and_scale_validation.py:537` used $R_{\mathrm{int}} = 0.30\,\Omega$ for the 16-window non-ideal battery sag benchmark while `line 666` used $R_{\mathrm{int}} = 0.15\,\Omega$ for the continuous 72\,h ENO duty sweep. Both parameterizations were re-audited in `eh_qshield_controlled_ablation_v4.json`, alongside a newly executed controlled **`NonEH_CoTrained_QShield`** baseline (`n=10` seeds across all 16 stratified windows on the 13 unseen UCLM test days).

### 2.2 Branch B1 (Ideal Lossless Battery, 16 Stratified Windows) & Branch B2 (Non-Ideal Sag $R_{\mathrm{int}}=0.30\,\Omega, V_{\mathrm{cut}}=3.0$\,V)

| Branch / Condition | Tier | Policy | $\bar{E}_{\mathrm{comp}}$ (J/c) | Viol (\%) | Final SOC (\%) | Min SOC (\%) | Energy Fail | Brownouts |
|---|---|---|---|---|---|---|---|---|
| **B1 Nominal** ($2000\,$mAh, $50\%$ init) | Normal | `NonEH_CoTrained_QShield` | `0.6963 ± 0.0072` | `4.52 ± 0.82` | `0.497` | `0.496` | `0.00` | `0.00` |
| **B1 Nominal** | Medium | `NonEH_CoTrained_QShield` | `0.9603 ± 0.0059` | `10.33 ± 0.27` | `0.496` | `0.495` | `0.00` | `0.00` |
| **B1 Nominal** | High | `NonEH_CoTrained_QShield` | `1.0994 ± 0.0037` | `20.52 ± 0.33` | `0.496` | `0.495` | `0.00` | `0.00` |
| **B1 Tight** ($500\,$mAh, $15\%$ init) | Normal | `NonEH_CoTrained_QShield` | `0.6963 ± 0.0072` | `4.52 ± 0.82` | `0.137` | `0.135` | `0.00` | `0.00` |
| **B1 Tight** | Medium | `NonEH_CoTrained_QShield` | `0.9603 ± 0.0059` | `10.33 ± 0.27` | `0.133` | `0.130` | `0.00` | `0.00` |
| **B1 Tight** | High | `NonEH_CoTrained_QShield` | `1.0994 ± 0.0037` | `20.52 ± 0.33` | `0.132` | `0.130` | `0.00` | `0.00` |
| **B2 Outdoor 100%** ($R_{\mathrm{int}}=0.30\,\Omega$) | Medium | `NonEH_CoTrained_QShield` | `0.9816 ± 0.0063` | `15.75 ± 0.44` | `0.084` | `0.080` | `311.68` | `3879.12` |
| **B2 Outdoor 100%** | High | `NonEH_CoTrained_QShield` | `1.1107 ± 0.0040` | `24.11 ± 0.22` | `0.084` | `0.080` | `178.18` | `3678.41` |
| **B2 Synth. Indoor 10%** | Medium | `NonEH_CoTrained_QShield` | `0.9827 ± 0.0065` | `16.01 ± 0.45` | `0.084` | `0.080` | `326.66` | `3868.78` |
| **B2 Synth. Indoor 10%** | High | `NonEH_CoTrained_QShield` | `1.1114 ± 0.0041` | `24.31 ± 0.22` | `0.084` | `0.080` | `187.94` | `3663.73` |
| **B2 Synth. Indoor 2%** | Medium | `NonEH_CoTrained_QShield` | `0.9828 ± 0.0064` | `16.03 ± 0.45` | `0.084` | `0.080` | `327.98` | `3867.87` |
| **B2 Synth. Indoor 2%** | High | `NonEH_CoTrained_QShield` | `1.1114 ± 0.0041` | `24.32 ± 0.22` | `0.084` | `0.080` | `188.85` | `3662.64` |

#### Key Paired Contrasts (`NonEH_CoTrained_QShield` minus `EH_v3_CoTrained_QShield`)
- **B1 Tight-Reserve Normal:** $\Delta \bar{E} = -0.0110$ (`[-0.0196, -0.0025]`, $p_{\mathrm{sf}}=0.01172$), $\Delta V = -0.93\,$pp (`[-1.94, +0.08]`, $p_{\mathrm{sf}}=0.06445$).
- **B1 Nominal High:** $\Delta \bar{E} = -0.0014$ (`[-0.0024, -0.0004]`, $p_{\mathrm{sf}}=0.01172$).
- **B2 Outdoor Medium:** $\Delta \bar{E} = -0.0043$ (`[-0.0098, +0.0011]`), $\Delta V = -0.32\,$pp (`[-0.64, -0.01]`, $p_{\mathrm{sf}}=0.04883$), $\Delta \text{EF} = -15.30$, $\Delta \text{BO} = -21.15$.
- **B2 Synth. Indoor 10% Medium:** $\Delta \bar{E} = -0.0051$, $\Delta V = -0.39\,$pp (`p_sf=0.04102`), $\Delta \text{EF} = -19.44$, $\Delta \text{BO} = -24.51$.
- **B2 Synth. Indoor 2% Medium:** $\Delta \bar{E} = -0.0053$, $\Delta V = -0.41\,$pp (`p_sf=0.03711`), $\Delta \text{EF} = -20.18$ (`[-39.42, -0.93]`, $p_{\mathrm{sf}}=0.04688$), $\Delta \text{BO} = -24.07$.
- **B2 High Violations:** Standalone `NonEH_CoTrained_QShield` lowers violations across all three irradiance traces (`-0.13 pp` Outdoor $p_{\mathrm{sf}}=0.04102$, `-0.15 pp` Indoor 10% $p_{\mathrm{sf}}=0.03516$, `-0.16 pp` Indoor 2% $p_{\mathrm{sf}}=0.02734$).
- **Conclusion:** Because standalone `Non-EH Co-Trained Q-Shield` matches or statistically outperforms `EH_v3 + Q-Shield` across both ideal and non-ideal short-horizon regimes, solar EH was scoped out of the primary claims into Section VI-F.

### 2.3 Continuous 72-Hour ENO Duty-Cycle Audit (`R_int = 0.15` vs. `0.30 Ohm`)
Across 72\,h UCLM trajectories (DayStart & NightStart), `R_int = 0.15` and `0.30 Ohm` behave nearly identically due to duty-cycle sleep dominance:
- **Outdoor 100% (`mean_harvest = 13.50 mA` DayStart, analytic $\delta^*_{\mathrm{nonideal}} = 0.014$):** At $\delta=0.01$ (`1%`), DayStart terminates at `60.79%` (`0.15 Ohm`) vs. `60.78%` (`0.30 Ohm`), and NightStart at `60.16%` vs. `60.15%` (`minSOC = 45.00%`); $\delta \ge 0.05$ (`5%`) depletes to `0.0%`.
- **Synthetic Indoor 10% (`1.85 mA`, $\delta^*=0.000$):** All duty cycles $\delta \ge 0.02$ deplete to `0.0%`; $\delta=0.001$ terminates at `47.77%` (`DayStart`) and `47.75%` (`NightStart`, same for both $R_{\mathrm{int}}$ values).
- **Synthetic Indoor 2% (`0.77 mA`, $\delta^*=0.000$):** All duty cycles $\delta \ge 0.02$ deplete to `0.0%`; $\delta=0.001$ terminates at `44.59%` (`DayStart`/`NightStart`).

---

## 3. Complete `v4` Additional Experimental Tables (`n = 10` Seeds)

### 3.1 Independent External `EDF-Crossover` Classical Heuristic (`external_edf_baseline_v4.json`)
| Condition | `EDF-Crossover` $\bar{E}_{\mathrm{comp}}$ (J/c) | `EDF-Crossover` Viol (\%) | `Co-Trained - EDF` $\Delta\bar{E}$ `[95% CI]` | `Co-Trained - EDF` $\Delta V$ `[95% CI]` ($p_{\mathrm{sf}}$) |
|---|---|---|---|---|
| Normal ($14.0$) | `0.8506 ± 0.0043` | `15.01 ± 0.39` | `-0.1547 [-0.1605, -0.1490]` | `-10.51 pp [-11.14, -9.89]` (`0.00195`) |
| Medium ($8.49$) | `1.3046 ± 0.0113` | `31.63 ± 0.76` | `-0.3435 [-0.3534, -0.3335]` | `-21.31 pp [-21.84, -20.78]` (`0.00195`) |
| High ($6.33$) | `1.4734 ± 0.0126` | `36.19 ± 0.73` | `-0.3731 [-0.3828, -0.3635]` | `-15.63 pp [-16.00, -15.26]` (`0.00195`) |
| Ext.-OOD ($4.50$) | `1.5911 ± 0.0111` | `41.10 ± 0.48` | `-0.4085 [-0.4171, -0.4000]` | `-6.53 pp [-6.82, -6.23]` (`0.00195`) |
| `a_day1` Burst | `1.0809 ± 0.0066` | `24.90 ± 0.48` | `-0.2172 [-0.2223, -0.2120]` (Or.) | `-10.13 pp [-10.55, -9.71]` (`0.00195`) |
| `s_day1` Burst | `0.8986 ± 0.0027` | `17.21 ± 0.37` | `-0.1721 [-0.1770, -0.1671]` (Or.) | `-12.35 pp [-12.93, -11.77]` (`0.00195`) |
| `R1` Step Drop | `1.0259 ± 0.0067` | `22.33 ± 0.44` | `-0.1829 [-0.1884, -0.1774]` (Or.) | `-11.35 pp [-11.75, -10.96]` (`0.00195`) |
| `R3` Adv. Osc. | `1.2065 ± 0.0058` | `28.86 ± 0.54` | `-0.2849 [-0.2903, -0.2794]` (Or.) | `-13.02 pp [-13.43, -12.61]` (`0.00195`) |

### 3.2 Stage 2 Model-Mismatch & Stale-Queue Stress (`model_mismatch_robustness_v4.json`, `n=10 × 10 ep`)
| Mismatch Axis | Setting | Tier | `Greedy-Rule` | `Binary-SafeRL` | `Zero-Retrain` | `Co-Trained Q-Shield` |
|---|---|---|---|---|---|---|
| **Baseline (`0` mismatch)** | Nominal | Med / High | `0.9690 (12.31%)` / `1.1117 (24.05%)` | `0.9911 (11.05%)` / `1.1401 (19.89%)` | `0.9441 (10.48%)` / `1.0907 (22.76%)` | `0.9615 (10.36%)` / `1.1010 (20.65%)` |
| **Wrong $\hat{C}_{\mathrm{edge}}$** | `0.50x` | Med / High | `0.9680 (12.97%)` / `1.1055 (24.75%)` | `0.9932 (11.35%)` / `1.1376 (20.14%)` | `0.9473 (11.55%)` / `1.0889 (23.79%)` | `0.9633 (11.20%)` / `1.0959 (21.32%)` |
| **Wrong $\hat{C}_{\mathrm{edge}}$** | `1.50x` | Med / High | `0.9695 (12.23%)` / `1.1123 (23.98%)` | `0.9921 (11.11%)` / `1.1435 (20.08%)` | `0.9433 (10.28%)` / `1.0918 (22.67%)` | `0.9636 (10.45%)` / `1.1052 (20.79%)` |
| **Power Weight Bias** | `Ptx-25%,Ploc+25%` | Med / High | `1.0282 (15.05%)` / `1.1778 (22.11%)` | `0.9911 (11.05%)` / `1.1401 (19.89%)` | `0.9866 (11.81%)` / `1.1383 (18.82%)` | `0.9856 (11.52%)` / `1.1181 (18.50%)` |
| **Power Weight Bias** | `Ptx+25%,Ploc-25%` | Med / High | `0.9914 (12.66%)` / `1.1117 (24.05%)` | `0.9911 (11.05%)` / `1.1401 (19.89%)` | `0.9777 (11.68%)` / `1.1010 (23.50%)` | `0.9727 (11.34%)` / `1.1035 (23.25%)` |
| **Concurrency Error** | $\Delta m_e = -2$ | Med / High | `0.9751 (12.70%)` / `1.1183 (24.38%)` | `0.9948 (11.42%)` / `1.1451 (20.31%)` | `0.9441 (10.33%)` / `1.0920 (22.68%)` | `0.9647 (10.63%)` / `1.1075 (20.98%)` |
| **Concurrency Error** | $\Delta m_e = +4$ | Med / High | `0.9718 (16.02%)` / `1.1009 (28.82%)` | `0.9958 (11.63%)` / `1.1432 (21.25%)` | `0.9565 (14.82%)` / `1.0962 (28.48%)` | `0.9738 (13.60%)` / `1.1011 (25.04%)` |
| **Stale Queues** | `1 slot` | Med / High | `0.9908 (15.67%)` / `1.1559 (29.71%)` | `1.0219 (14.89%)` / `1.1793 (23.56%)` | `0.9766 (14.61%)` / `1.1417 (28.53%)` | `0.9929 (14.30%)` / `1.1332 (24.19%)` |
| **Stale Queues** | `2 slots` | Med / High | `1.0045 (18.04%)` / `1.1840 (34.33%)` | `1.0438 (17.63%)` / `1.2036 (26.26%)` | `0.9931 (17.05%)` / `1.1764 (33.33%)` | `1.0095 (16.71%)` / `1.1532 (26.94%)` |
| **Stale Queues** | `3 slots (300ms)` | Med / High | `1.0135 (20.07%)` / `1.2076 (38.89%)` | `1.0527 (19.43%)` / `1.2139 (28.10%)` | `1.0015 (18.92%)` / `1.2043 (38.20%)` | `1.0209 (18.43%)` / `1.1633 (29.04%)` |

### 3.3 Traffic-Proxy Compression Exponent $\alpha$ & Hardware Power Profiles (`proxy_and_power_sensitivity_v4.json`)
- **Proxy $\alpha$ on `a_day1` (`Q_Shield_CoTrained_EWMA` / `ZeroRetrain_EWMA` / `Greedy_EWMA` / `Binary_SafeRL_EWMA`):**
  - $\alpha = 0.333$: Co-Tr. `0.8273 (9.22%)`, Zero-R. `0.8289 (9.85%)`, Greedy `0.8474 (11.62%)`, SafeRL `0.8483 (8.52%)`
  - $\alpha = 0.500$: Co-Tr. `0.8755 (13.56%)`, Zero-R. `0.8746 (14.12%)`, Greedy `0.8911 (15.64%)`, SafeRL `0.8986 (12.36%)`
  - $\alpha = 0.667$: Co-Tr. `0.9068 (16.92%)`, Zero-R. `0.9068 (17.37%)`, Greedy `0.9236 (18.85%)`, SafeRL `0.9313 (15.55%)`
  - $\alpha = 1.000$: Co-Tr. `0.9170 (17.86%)`, Zero-R. `0.9180 (18.35%)`, Greedy `0.9339 (19.76%)`, SafeRL `0.9414 (16.40%)`
- **Power Profiles (`LowTX` $C_x^*=4.202$; `Baseline` $10.067$; `HighTX` $20.426$):**
  - `LowTX` Med: Co-Tr. `0.8169 ± 0.0066 (12.32%)`, Zero-R. `0.8442 (14.68%)`, Stress-Al. `0.8721 (12.71%)`, Greedy `0.9247 (19.38%)`.
  - `HighTX` Med: Zero-R. `1.0168 ± 0.0105 (11.82%)`, Co-Tr. `1.0243 ± 0.0096 (11.84%)`, Greedy `1.0287 (12.66%)`, Stress-Al. `1.1441 (12.71%)`.

### 3.4 Wireless PHY/MAC, Scalability/Workload Paired CIs, and CPU Timing (`wireless_scalability_and_cpu_audit_v4.json`)
- **Reproducibility Command (`Branch A2` & Scalability):** `python run_physical_and_scale_validation.py --workers 10 --episodes 20` (or `python publication/reproduce_all_v4.py --full --include-v3-phy`) regenerates `phy_mac_validation_10seed_v3.json` (Table IX), `scalability_workload_v3.json`, `nonideal_eh_sensitivity_v3.json`, and `compute_footprint_audit.json` directly from [phy_mac_channel.py](file:///D:/Resilient_Task_Offloading/phy_mac_channel.py).
- **Branch A2 PHY/MAC (`Co-Trained EWMA` vs. `Binary-SafeRL EWMA`):**
  - Normal (`-92 dBm`): $\Delta \bar{E} = -0.1187$ `[-0.1454, -0.0919]`, $\Delta V = -2.66\,$pp `[-3.29, -2.03]` ($p_{\mathrm{sf}}=0.00195$).
  - Medium (`-80 dBm`): $\Delta \bar{E} = -0.1194$ `[-0.1435, -0.0954]`, $\Delta V = -1.79\,$pp `[-2.32, -1.27]` ($p_{\mathrm{sf}}=0.00195$).
  - High (`-73 dBm`): $\Delta \bar{E} = -0.1081$ `[-0.1331, -0.0831]`, $\Delta V = +3.42\,$pp `[+0.46, +6.39]` ($p_{\mathrm{sf}}=0.03125$).
  - Dynamic Burst: $\Delta \bar{E} = -0.1209$ `[-0.1481, -0.0937]`, $\Delta V = -1.44\,$pp `[-2.21, -0.68]` ($p_{\mathrm{sf}}=0.00781$).
- **Host-CPU Single-Thread Inference (`compute_footprint_audit.json`, `n=10,000`):**
  - `CoTrained_end_to_end`: `0.0760 ms` mean (`0.0699` median, `0.1968 ms` p99).
  - `ZeroRetrain_end_to_end`: `0.1871 ms` mean (`0.1663` median, `0.5218 ms` p99).
- **Per-Slot Active-UE Host-CPU Scaling (`wireless_scalability_and_cpu_audit_v4.json`):**
  - `(20, 2)` (`5` active UEs): `1.2861 ms` mean (`3.2338 ms` p99).
  - `(40, 4)` (`10` active UEs): `4.7052 ms` mean (`8.1658 ms` p99).
  - `(60, 6)` (`22` active UEs): `13.5059 ms` mean (`20.6587 ms` p99).
- **Analytical MCU Upper-Bound Estimate (NOT measured silicon):** `4,928` MLP MACs + `~200` scalar Stage 2 ops $\le 15{,}000$ conservative INT8 cycles on $64\,$MHz ARM Cortex-M4 at $15\,$mW active power $\implies 0.2344\,$ms latency and $3.516\,\mu$J/decision (`~0.0005%` of a `0.7 J` task).
