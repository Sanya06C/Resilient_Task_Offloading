# Claim-to-Evidence Verification Report (`QShield_Revised_IEEE`)

**Verified Manuscript:** `publication/QShield_Revised_IEEE.tex` / `publication/QShield_Revised_IEEE.pdf`  
**Authoritative Evidence Source:** `publication/evidence_v3/` (12 JSON files + `tables_v3/v3_executive_summary.md`)  
**Automated Integrity Check:** `python publication/check_evidence_v3.py` $\to$ **PASS** (`1,232` paired blocks verified to $<10^{-9}$; `L3 == NoQ_Aligned` and sensitivity defaults verified to $<10^{-12}$).

---

## 1. Algorithmic, Equation, and Implementation Verification

| Claim / Formula in Revised Manuscript | Verified Source Code Reference | Status | Notes |
|---|---|---|---|
| Shared MEC environment: $N_{\mathrm{UE}}=20$, $N_{\mathrm{edge}}=2$, $T_{\mathrm{arr}}=100$, $T=110$, $\Delta t=0.1$\,s, $p_{\mathrm{arr}}=0.30$, $s\sim\mathcal{U}[1,7]$, $d\in\{0.197,0.297,0.397\}$, $D_{\max}=10$, $C_{\mathrm{loc}}=2.6$, $C_{\mathrm{edge}}=42.0$, $C_{\mathrm{nom}}=14.0$ | `Config.py`, `MEC_Env.py` | **Verified** | Exact match. |
| Scenario power constants: $P_{\mathrm{loc}}=2.0$\,W, $P_{\mathrm{tx}}=2.3$\,W, $P_{\mathrm{idle}}=0.1$\,W, $P_{\mathrm{edge}}=5.0$\,W | `accounting.py` (`power_time_v1`) | **Verified** | Disclosed as scenario parameters, not bench transceiver measurements. |
| Analytic crossover $C_x^*(d) = P_{\mathrm{tx}} C_{\mathrm{loc}} / (P_{\mathrm{loc}} d) \in \{15.18, 10.07, 7.53\}$ and Eq. (5) with edge idling | `analytic_operating_region.py` | **Verified** | Exact algebraic match. |
| Stage 1 MLP architecture: $9\to 64\to 64\to (V:1, A:3)$, $5{,}060$ params, $4{,}928$ MACs, $19.77$\,KiB `float32` | `evidence_v3/compute_footprint_audit.json`, `shielded_qeco_trainer.py` | **Verified** | Exact match. |
| Stage 1 aligned reward Eq. (6): $R_{t,u} = -E_{\mathrm{UE}} - 1.0\,E_{\mathrm{waste}} - 3.5\,\mathbb{I}[\mathrm{viol}] - 0.03\,D_{\mathrm{tot}}$ | `shielded_qeco_trainer.py:131–137` | **Verified** | Exact match. |
| Stage 1 masked Double-DQN target Eq. (7) with terminal factor $(1 - d_t)$ | `shielded_qeco_trainer.py:173–195` | **Verified (Fixed)** | Added $(1-d_t)$ missing in `QShield_Final_Submission.tex`. |
| Stage 2 trust gate Eq. (8)–(9): $\gamma_{\mathrm{base}}\in\{0.38, 0.06\}$, $\kappa_{\mathrm{ood}}=25.0$ on $[5.5,14.5]$, $\iota_0=0.25$ | `q_shield_selector.py:454–496` | **Verified (Fixed)** | Generalized $\gamma_{\mathrm{base}}$ to cover both Co-Trained and Zero-Retrain modes. |
| Stage 2 feasible scoring Eq. (10) ($\lambda_{\mathrm{bal}}=0.06$, $\lambda_{\mathrm{slack}}=0$) and fallback Eq. (11) ($\lambda_{\mathrm{blk}}=0.04$) | `q_shield_selector.py:505–548` | **Verified** | Exact match; `No-Q` vs `No-Q Aligned` tie-breaking difference (`0` vs `Original QECO` proposal) documented. |
| Stage 2 causal lookahead assumptions (zero future arrivals, frozen $m_e(t)$, point $\hat{C}_{t,u}$) | `q_shield_selector.py:242–412` | **Verified (Reframed)** | Removed formal "guarantee" claims; framed strictly as causal feasibility shielding. |
| Asymmetric EWMA Eq. (12) ($\alpha_\downarrow=0.50$, $\alpha_\uparrow=0.25$) and pre-update innovation $\bar{\iota}_{t,u}$ ($\beta_\iota=0.40$, $0.15$ beacon blend) | `q_shield_selector.py:92–162` | **Verified (Fixed)** | Corrected innovation formula to use pre-update prior $\hat{C}_{t-1,u}$. |
| Zero-shot multi-edge projection for $N_{\mathrm{edge}}>2$ (2 least-loaded edges into 9-feature MLP) | `external_baselines.py:53–102` | **Verified (Added)** | Explicitly documented in Sections IV and VII. |
| `Nominal-QECO-Fixed` architecture & reward (bug-free shared 9-feature MLP at $C_{\mathrm{nom}}=14.0$) | `shielded_qeco_trainer.py:338–370` | **Verified (Clarified)** | Transparently distinguished from legacy 20-UE TF LSTM. |
| `Lyapunov-DPP` validation trade-off ($V=10$ vs $V=20$ on seeds `{9001, 9002}`) | `evidence_v3/lyapunov_dpp_validation.json` | **Verified (Disclosed)** | Reported both $V=10$ and $V=20$ validation results honestly. |
| Branch A2 5.2 GHz PHY/MAC parameters (PL, $K=3$\,dB, AR(1) $0.85$, 7-tier MCS, PER, $N_{\mathrm{ARQ}}=3$) | `phy_mac_channel.py` | **Verified** | Exact match. |
| Branch B2 `NonIdealBatteryV3` Eq. (4) ($V_{\mathrm{OC}}$, $R_{\mathrm{int}}=0.30\,\Omega$, $V_{\mathrm{cut}}=3.0$\,V, $\eta_{\mathrm{MPPT}}=0.85$) | `run_physical_and_scale_validation.py:420–494` | **Verified** | Exact match. |

---

## 2. Numerical Results & Statistical Claims Verification

All values cross-checked directly against `publication/evidence_v3/*.json` and `publication/tables_v3/v3_executive_summary.md` ($n=10$ matched seeds `{201..210}` evaluated on workload seeds `{1101, 2202, ..., 1010}`, 20 episodes/seed; 10 episodes/seed on 15-point sweep):

| Experiment / Metric Claim | Manuscript Value | Evidence Archive Value (`evidence_v3/`) | Match? |
|---|---|---|---|
| **Static Normal ($14.0$):** Original QECO / Nominal-Fixed / Zero-Retrain / Co-Trained ($\bar{E}_{\mathrm{comp}}$, Viol) | `0.7795` ($7.24\%$) / `0.7067` ($4.09\%$) / `0.6926` ($4.64\%$) / `0.6959` ($4.50\%$) | `static_stress_v3.json` exact match | **Exact** |
| **Static Medium ($8.49$):** Co-Trained vs. Stress-Aligned / CMDP-DRL / Lyapunov-DPP / Binary-SafeRL / Greedy | `0.9612` ($10.32\%$) vs. `0.9969` ($12.66\%$), `1.0078` ($13.03\%$), `1.0459` ($13.09\%$), `0.9912` ($11.01\%$), `0.9683` ($12.19\%$) | `static_stress_v3.json` exact match | **Exact** |
| **Static High ($6.33$):** Zero-Retrain (`1.0894`, $22.63\%$), Co-Trained (`1.1003`, $20.56\%$), Binary-SafeRL (`1.1382`, $19.79\%$) | Exact values + honest trade-off (`+0.77` pp viol vs. `-0.0380` J/task) | `static_stress_v3.json` exact match | **Exact** |
| **Static Extreme-OOD ($4.50$):** Co-Trained UE SD $\pm 3.13$\,J vs. Stress-Aligned $\pm 31.91$\,J ($10.2\times$), CMDP $\pm 31.02$\,J ($9.9\times$), Binary-SafeRL $\pm 18.05$\,J ($5.8\times$) | Exact SD ratios + OOD violation trade-off (`+4.11` pp vs. Binary-SafeRL) | `static_stress_v3.json` exact match | **Exact** |
| **Reward Parity (`Stress-Aligned` vs. `Stress-QECO`):** `p_sf` across 4 tiers | $\bar{E}_{\mathrm{comp}}$: `0.912/0.357/0.400/0.447`; Viol: `0.613/0.498/0.746/0.457` | `static_stress_v3.json` exact match | **Exact** |
| **8-Stage Ablation (`L0`–`L6`):** `L3 == NoQ_Aligned` ($<10^{-12}$); `L3b` $\lambda_{\mathrm{slack}}=0.08$ neutral (`p_sf=0.695/0.557`); `L5 vs L4` High viol `-2.07` pp ($d_z=-7.04, p_{\mathrm{Holm,sf}}=0.0176$) | Exact match across Table IV and text | `ablation_ladder_v3.json` exact match | **Exact** |
| **Dynamic Traces (`a_day1`, `s_day1`, `R1`, `R3`):** Oracle & EWMA $\bar{E}_{\mathrm{comp}}$, Viol, and EWMA MAE (`0.65`, `0.11`, `0.28`, `1.14`) | Exact values + honest reporting of `Lyapunov-DPP`/`Binary-SafeRL` lower violations at higher energy | `dynamic_traces_v3.json` exact match | **Exact** |
| **Branch A2 (5.2 GHz PHY/MAC):** EWMA vs. `OraclePHY` (`18.5` vs `58.8` drops Normal; `21.4` vs `42.3` Dynamic Burst) + `PHY_High` trade-off (`Lyapunov-DPP` $37.79\%$ vs `Co-Trained EWMA` $44.80\%$) | Exact values across Table VI and text | `phy_mac_validation_v3.json` exact match | **Exact** |
| **Beacon-Drop Sweep ($p_{\mathrm{drop}}\in[0,100]\%$):** Flat through $50\%$ (`35.57% -> 34.92%` Co-Trained on Dynamic Burst); spike at $100\%$ (`48.45%`) | Exact match | `phy_mac_validation_v3.json` exact match | **Exact** |
| **Branch B1/B2 (EH & Non-Ideal Sag):** 72\,h ENO $\delta^*$ (`1.733% -> 1.418%` Outdoor; `0.008%` / `0%` Synth 10%/2%); Tight-Reserve High viol drops `23.96% -> 20.71%` (B1) and `27.70% -> 24.24%` (B2) | Exact values + Normal `Non-EH` trade-off (`4.22%` vs `5.07%`) | `eh_branch_b1_v3.json`, `eh_nonideal_branch_b2_v3.json` | **Exact** |
| **Scalability & Workload Heterogeneity:** `(20,2) -> (40,4) -> (60,6)` & `(40,2)`, $p_{\mathrm{arr}}\in\{0.20,0.30,0.45\}$, $D_{\max}\in\{8,10,14\}$ | Exact values + explicit light-load/relaxed-deadline `Greedy` energy nuance | `scalability_workload_v3.json` exact match | **Exact** |
| **Compute Footprint & Global FDR (`F7`):** `5,060` params, `4,928` MACs, `19.77` KiB, `0.0760` ms mean (`0.1968` ms p99); `904/1,232` blocks survive $q_{\mathrm{BH,sf}}\le 0.05$ (`894` parametric $t$) | Exact match | `compute_footprint_audit.json`, `global_fdr_summary.json` | **Exact** |

---

## 3. Unresolved Limitations & Experiments Genuinely Required for Future Work

No major new simulation experiments were needed to support the claims in `QShield_Revised_IEEE.pdf` (every claim is bounded strictly to what `evidence_v3/` proves). The following five gaps remain genuinely outside the current simulation evidence and represent the concrete experimental work required for a subsequent hardware/systems publication or journal extension:

1. **Bare-Metal Embedded MCU & Hardware-in-the-Loop (HIL) RF Validation:** Current latency numbers (`0.0760` ms mean, `0.1968` ms p99) are single-thread host-CPU (`x86_64`) Python/NumPy timings rather than quantized `int8` execution on an ARM Cortex-M4/M33 or RISC-V RTOS node coupled to physical sub-6 GHz industrial RF transceivers (e.g., Wi-Fi 6 / private 5G URLLC).
2. **Empirical Indoor Factory Photovoltaic Measurements:** Branch B2's $10\%$ and $2\%$ indoor profiles are synthetic mathematical attenuations of outdoor UCLM PV traces (`I_ind = k * I_out + 0.5 mA`). Validating ENO feasibility indoors requires real indoor factory-floor illuminance and PV current measurements (e.g., LED/fluorescent warehouse lighting with indoor-tuned amorphous-Si/perovskite cells).
3. **Bench-Calibrated Node Power Profiling:** The power constants ($P_{\mathrm{loc}}=2.0$\,W, $P_{\mathrm{tx}}=2.3$\,W, $P_{\mathrm{idle}}=0.1$\,W, $P_{\mathrm{edge}}=5.0$\,W) are inherited benchmark scenario parameters. Measuring actual active/sleep/RF-TX power curves on a target IIoT board will shift the exact numeric crossover thresholds $C_{\mathrm{offload}}^*(d,m_e)$ (while preserving Eq. (5)'s analytical form).
4. **End-to-End Shield-in-the-Loop EH Co-Training:** Branches B1/B2 fuse a separately trained `EH-QECO v3` critic with `Co-Trained Q-Shield` via SOC-weighted $Q$-interpolation. Jointly co-training a single battery-and-capacity-conditioned critic directly inside the equivalent-circuit battery sag and Stage 2 shield loop would test whether Normal-stress EH conservativeness (`5.07%` vs. `4.22%` violations) can be eliminated.
5. **Native Multi-Edge Architecture & Multi-Hop Industrial Topologies:** Scalability to $N_{\mathrm{edge}}\in\{4,6\}$ currently projects the two least-loaded edge servers into the 2-edge MLP input rather than training a permutation-invariant (e.g., DeepSets/attention) critic natively over arbitrary $N_{\mathrm{edge}}$ servers, and the topology assumes single-hop star uplinks without multi-hop mesh forwarding or time-sensitive networking (TSN) scheduling delays.
