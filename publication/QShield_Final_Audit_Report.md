# Q-Shield v3 Final Verification & Audit Report

**Scope:** Complete code, empirical benchmark, statistical multiplicity, footprint, and manuscript audit for [QShield_Final_Submission.tex](file:///D:/Resilient_Task_Offloading/publication/QShield_Final_Submission.tex) and [QShield_Final_Manuscript.md](file:///D:/Resilient_Task_Offloading/publication/QShield_Final_Manuscript.md).  
**Strict Isolation Check:** Zero modifications were made to `publication/evidence_v2/`, `publication/tables_v2/`, `publication/figures_v2/`, or `publication/Resilient_Task_Offloading_IIoT_QShield_v2.tex`. All v3 outputs reside strictly in `publication/evidence_v3/`, `publication/tables_v3/`, `publication/figures_v3/`, and `publication/QShield_Final_*`.

---

## 1. Software, Checkpoints, and Unit-Test Verification

| Artifact | Purpose & Scope | Verification Status |
| :--- | :--- | :--- |
| [q_shield_selector.py](file:///D:/Resilient_Task_Offloading/q_shield_selector.py) | Stage 2 shield + `use_edge_tiebreak: bool = True` + `OnlineCapacityEstimator` (`beacon_drop_prob`, zero-volume ARQ floor `frac > 1e-6`, `N_edge > 2` lookup safety) | 30/30 unit tests pass (`test_q_shield.py` + `test_v3_extensions.py`, `0.816s`) |
| [shielded_qeco_trainer.py](file:///D:/Resilient_Task_Offloading/shielded_qeco_trainer.py) | Stage 1 co-trainer + new `--mode unshielded_aligned` (aligned Eq. (6) reward + EWMA curriculum) & `--mode nominal_fixed` (bug-fixed `C_nom=14.0` baseline) | Trained 10 matched seeds `{201..210}` each (`150.9s` & `195.9s`, exit 0) |
| [external_baselines.py](file:///D:/Resilient_Task_Offloading/external_baselines.py) | Literature baselines: `CMDP-DRL` (Lagrangian dual ascent), `LyapunovDPPController` ($V_{\mathrm{lyap}}=10$ validated over `{2,5,10,20}`), `BinarySafeRLShield`, `project_q_values_multi_edge` | Trained 10 CMDP seeds (`170.6s`, exit 0); Lyapunov validation JSON saved |
| [phy_mac_channel.py](file:///D:/Resilient_Task_Offloading/phy_mac_channel.py) | Branch A2 stochastic `5.2` GHz PHY/MAC (path loss $n=2.8$, $4$ dB shadow, AR(1) Rician/Rayleigh fading, `-85` dBm leakage, `7`-tier MCS, PER outage, `N_ARQ=3`) | Verified by unit tests + 10-seed Branch A2 run |
| [stats_v3.py](file:///D:/Resilient_Task_Offloading/publication/stats_v3.py) | Exact paired sign-flip ($2^{10}=1{,}024$), paired $t$, Wilcoxon, Cohen's $d_z$, Holm–Bonferroni, Benjamini–Hochberg, global `F7` FDR | Unit-tested + invariant-checked |
| [check_evidence_v3.py](file:///D:/Resilient_Task_Offloading/publication/check_evidence_v3.py) | Machine-verifies every JSON, paired block, multiplicity family, and cross-table equivalence in `evidence_v3/` | **PASS:** `1,232` paired blocks verified to `<1e-9`; `L3 == NoQ_Aligned` & sensitivity defaults `<1e-12`; `check_evidence_v2.py` also passes (`728` blocks) |

---

## 2. Structural & Methodological Reconciliations Verified

1. **Legacy `MEC_Env.py:524–529` TX-Queue Bug Isolation (`Nominal-QECO-Fixed`):**  
   In `MEC_Env.py:526`, the TX-queue update block overwrites `self.t_ue_comp[ue_index]` instead of `self.t_ue_tran[ue_index]`, leaving `t_ue_tran` stuck at `-1.0` (obs feature 3 drifts to `-t`) while clobbering `t_ue_comp` (obs feature 2 collapses to `0` on local actions). Retraining at fixed nominal $C=14.0$ after fixing line 526 cuts Medium violations from `23.72%` to `14.45%` and High energy from `1.6141` to `1.3348` J/task, yet `Co-Trained Q-Shield` still outperforms `Nominal-QECO-Fixed` by `-0.0880` J/task and `-4.13` pp at Medium, `-0.2345` J/task and `-4.80` pp at High, and `-0.4480` J/task at Extreme-OOD (all `p_sf = 0.00195`, `p_holm_sf = 0.04297`).
2. **Reward & Curriculum Alignment (`Stress-QECO-Aligned` vs. `Stress-QECO`):**  
   Across all 4 static regimes (Normal / Medium / High / Extreme-OOD), `Stress-QECO-Aligned` and legacy `Stress-QECO` are statistically indistinguishable on J/task (`p_sf = 0.912 / 0.357 / 0.400 / 0.447`) and violations (`p_sf = 0.613 / 0.498 / 0.746 / 0.457`), refuting any hypothesis that reward or curriculum differences drove `Q-Shield`'s improvements.
3. **Ablation & Sensitivity Numeric Reconciliation:**  
   `L3_Plus_Edge_Balance` and `Q_Shield_NoQ_Aligned` match to `<1e-12` (`0.7028 / 0.9502 / 1.0917 / 1.1810` J/task; `6.46% / 10.99% / 22.77% / 34.49%` violations across Normal / Medium / High / Extreme-OOD). `L3 - L2 = 0.0000` on Medium/High is explained transparently because physical `idle_energy` in `_simulate_edge` already incorporates `m_e + 1` scaling on symmetric edges. `L3b` uses exact code value `lambda_slack = 0.08`. Sensitivity defaults (`gamma_in=0.38`, `lambda_slack=0`, `lambda_edge_balance=0.06`, `R2 sigma=0`) match main static results to `<1e-12`.
4. **Exact Trust-Gate, Trace, and Model Equations Verified Against Code:**  
   - Environment (`Config.py`): $T=110$ (`100` arrival + `10` drain), $s_{t,u}\sim\mathcal{U}[1,7]$, $C_{\mathrm{loc}}=2.6$, $C_{\mathrm{edge}}=42.0$, Stage 1 training (`35` steps/ep $= 8{,}750$, $\gamma=0.90$, Adam $\mathrm{lr}=10^{-3}$, Huber $\delta=1.0$, buffer `50,000`, batch `128`, Polyak $\tau=0.015$, grad clip `5.0`, $\epsilon: 0.85\to 0.05$).  
   - Envelope gate: $1$ on `[5.5, 14.5]`, $\exp(-25.0\,\delta_{\mathrm{oob}}^2)$ outside (`0.44` at `4.5`, `0.04` at `3.5`); Cauchy innovation gate $1/(1+(\bar{\iota}/0.25)^2)$; Zero-Retrain gate $\min(1,\hat{C}/C_{\mathrm{nom}})^2$ ($\gamma_0=0.06$).  
   - `R3`: piecewise-constant `15`-slot (`1.5` s) step oscillation `[14.0, 5.0, 11.0, 4.5, 13.0, 6.0, 14.0, 5.5]` units/s.  
   - `EH-QECO v3`: feature 11 = instantaneous ZOH $\mathrm{clip}(I_{\mathrm{source}}(t)/200.0, 0, 1)$; Lyapunov SOC-barrier reward + mean-centered SOC-weighted Q-fusion.  
   - Citations: `Brenner2024` framed strictly as wired smart-factory flow-level captures (Branch A1); `Kuzman2019` and `UCLMData` cited for Branch B1 outdoor solar; `Tutuncuoglu2023` removed as an EH reference.
5. **Strict Separation of Physical Fidelity & Synthetic Sweeps:**  
   - **Branch A1** (wired flow-level traffic proxy) vs. **Branch A2** (stochastic `5.2` GHz PHY/MAC fading + ARQ + beacon drops).  
   - **Branch B1** (ideal outdoor UCLM solar PV, 6-block full matrix with SDs) vs. **Branch B2** (`NonIdealBatteryV3` with $R_{\mathrm{int}}$, $V_{\mathrm{cut}}=3.0$ V sag, $\eta_{\mathrm{MPPT}}=0.85$, cumulative UE-slot sag brownouts per 5-ep window `3,648–4,039`, plus explicitly labeled **synthetic** `10%` and `2%` indoor irradiance sensitivities).

---

## 3. Global Statistical Multiplicity Summary (`F1`–`F7`)

- **Archive Size:** `m = 1,232` paired `n=10` seed blocks across 6 families (`F1` Static Stress, `F2` Dynamic Traces, `F3` Ablation Increments, `F4` Branch B1 EH, `F5` Branch A2 PHY/MAC, `F6` Branch B2 Non-Ideal EH).
- **Global Benjamini–Hochberg FDR (`F7`):** Verified in [global_fdr_summary.json](file:///D:/Resilient_Task_Offloading/publication/evidence_v3/global_fdr_summary.json): **`904` rejections** at $q_{\mathrm{BH,sf}} \le 0.05$ (`894` under parametric paired $t$).
- **Minimum Exact Sign-Flip $p$-value:** $2/2^{10} = 0.001953125$, adjusted via Holm–Bonferroni within each family (`p_holm_sf = 0.04297` in `F1`, `0.01758` in `F3`).

---

## 4. Measured Footprint & Host-CPU Single-Thread Latency

Recorded in [compute_footprint_audit.json](file:///D:/Resilient_Task_Offloading/publication/evidence_v3/compute_footprint_audit.json) (`OPENBLAS_NUM_THREADS=1`, Intel64 x86_64, Python `3.14.11`, NumPy `2.5.5`, `N=10,000` warm-started iterations):

- `CoTrained_QShield_and_StressQECO` (`9->64->64->(1,3)`): `5,060` params, `4,928` MACs, `20,240` B (`19.77` KiB `float32`, `5,060` B `int8` projected).
- `EH_QECO_v3` (`11->48->48->(1,3)`): `3,124` params, `3,024` MACs, `12,496` B (`12.20` KiB `float32`).
- `Original_QECO` (`20`-UE D3QN-LSTM): `2,884` params/UE (`11.27` KiB), `57,680` params total (`225.31` KiB).
- Latency (ms): `FastDuelingMLP.q_values` mean `0.01167` (p99 `0.0215`); `QShieldSelector.select` mean `0.06715` (p99 `0.14911`); `CoTrained_end_to_end` mean `0.07601` (med `0.0699`, p95 `0.0908`, p99 `0.1968`); `ZeroRetrain_end_to_end` mean `0.18707` (med `0.1663`, p95 `0.31601`, p99 `0.52183`).

---

## 5. Honest Negative/Trade-off Findings & Remaining Limitations

1. **Trade-offs Where Baselines Lower Violations at Higher Energy:**  
   - At Normal (`14.0`): `Lyapunov-DPP` (`3.32%`) and `Binary-SafeRL` (`3.61%`) beat `Co-Trained` (`4.50%`) on violations but spend more J/task (`0.7243` and `0.7143` vs. `0.6959`).  
   - At High (`6.33`) and Extreme-OOD (`4.50`): `Binary-SafeRL` (`19.79%`, `30.47%`) and OOD `CMDP-DRL` (`30.85%`) lower violations strictly via higher J/task (`+0.0380` to `+0.0990` J/task) and `6–10x` larger OOD UE energy SD (`±18.05`/`±31.02` J vs. `±3.13` J).  
   - On Dynamic Traces: `Lyapunov-DPP` (`12.86%` `a_day1`, `4.25%` `s_day1`, `14.25%` `R3`) trades `+0.071–+0.079` J/task on `a_day1`/`R1`/`R3` (`+0.0318` on `s_day1`), whereas `Binary-SafeRL` (`10.19%` `R1`) trades `+0.019–+0.035` J/task (`+0.0262` on `R1`) over `Co-Trained Q-Shield`; EWMA lags `R3` `1.5` s steps (`MAE=1.14`).  
   - At `PHY_High` (`-73` dBm): `Lyapunov-DPP` (`37.79%`), `OraclePHY` (`38.18%`), and `CMDP-DRL` (`39.28%`) get lower violations than `Q-Shield EWMA` (`44.01–44.80%`) at higher J/task.  
   - On Branch B1 Normal stress: `NonEH_Enabled` (`4.22%`) beats `EH_v3 + Q-Shield` (`5.07–5.59%`) due to conservative SOC preservation.
2. **Stated Limitations (Preserved Explicitly in Manuscript):**  
   - No physical HIL radio transceiver tests or bare-metal Cortex-M/RISC-V embedded MCU/RTOS cycle measurements.  
   - No measured indoor factory PV traces (Branch B2 indoor profiles are explicitly synthetic attenuations of UCLM outdoor data).  
   - Uncalibrated scenario power constants (`2.0/2.3/0.1/5.0` W) and SOC-weighted Q-fusion without end-to-end EH co-training.  
   - Single-hop MEC star topology (no multi-hop IIoT mesh forwarding).
