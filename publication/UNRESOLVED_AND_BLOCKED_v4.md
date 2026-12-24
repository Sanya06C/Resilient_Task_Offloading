# Unresolved Limitations & Blocked Hardware / Dataset Items (`Q-Shield` v4)

All simulation, statistical, reproducibility, and manuscript issues resolvable within the workspace have been completed and verified. The remaining items are physical-world or external-data boundaries outside local software execution and are disclosed transparently in **Section VII (Threats to Validity)** and [VENUE_ASSESSMENT_v4.md](file:///D:/Resilient_Task_Offloading/publication/VENUE_ASSESSMENT_v4.md):

1. **Physical 5.2 GHz Wireless RF / Edge Testbed (Hardware-in-the-Loop):**
   - **Status:** Blocked (no SDR/Wi-Fi 6/private-5G hardware testbed in workspace).
   - **Manuscript Handling:** Framed explicitly as simulation-only validation; Branch A2 provides stochastic Rician/Rayleigh + AR(1) + ARQ channel evaluation rather than physical RF traces.
2. **Bare-Metal Microcontroller Timing & Measured Energy Consumption:**
   - **Status:** Blocked (no physical ARM Cortex-M4/M33 or RISC-V target board / power analyzer attached).
   - **Manuscript Handling:** Only measured Python/NumPy single-thread host-CPU arrival latency (`0.0760 ms` mean, `0.1968 ms` p99) and batch slot latencies (`1.286–13.506 ms`) are reported as measurements; the `0.234 ms` / `3.52 uJ` Cortex-M4 bound is explicitly labeled as an **analytical upper-bound estimate**.
3. **Raw Wired Factory Traffic Captures (`day2` Parquet) & Wireless Spectrum Captures:**
   - **Status:** Blocked (`day2` raw capture is not locally bundled in `network_stress_profiles/`, and [Brenner et al., 2024] originates from a wired smart-factory network).
   - **Manuscript Handling:** Disclosed transparently in Section III-B, Section VII, and [DATASET_PROVENANCE_v4.md](file:///D:/Resilient_Task_Offloading/publication/DATASET_PROVENANCE_v4.md); sensitivity to the compression proxy exponent $\alpha \in [1/3, 1.0]$ and stochastic $5.2\,$GHz PHY/MAC fading mitigate reliance on fixed proxy assumptions.
4. **Native Permutation-Invariant Multi-Edge Critic (`N_edge > 2`):**
   - **Status:** Architectural scope boundary (Stage 1 Dueling MLP outputs `3` discrete Q-values: local + 2 edge slots).
   - **Manuscript Handling:** Documented in Section IV-B1 and Section VII as a **zero-shot top-2 server projection** for Stage 1 paired with native all-server Stage 2 FIFO screening for $(40,4)$ and $(60,6)$ cells.
5. **Measured Indoor Factory Photovoltaic Traces & Long-Horizon Battery-Aware Co-Training:**
   - **Status:** Scoped out / external trace missing (`10%` and `2%` indoor profiles are synthetic mathematical attenuations of outdoor UCLM PV traces).
   - **Manuscript Handling:** Solar EH was audited via controlled `NonEH + Q-Shield` ablation (`eh_qshield_controlled_ablation_v4.json`), found to add zero/negative marginal benefit over standalone Q-Shield on short horizons, and cleanly scoped out of primary claims into Section VI-F and Future Work.
6. **Sample Size for Pooled Multiplicity (`n = 10` vs. `n >= 20` DRL Seeds):**
   - **Status:** Compute/checkpoint boundary (full 10-seed trained checkpoints already trained across `Co-Trained`, `Stress-Aligned`, `Nominal-Fixed`, `CMDP-DRL`, `Binary-SafeRL`).
   - **Manuscript Handling:** Algebraically derived the $m_{\max}=25$ Holm–Bonferroni limit at $n=10$ ($p_{\min}=0.001953$), scoped Holm tests strictly to sub-families ($m \le 22$), prioritized raw paired CIs over $p$-counts, and moved exploratory $1{,}232$-contrast `F7` BH-FDR to [QShield_Supplementary_Stats_v4.md](file:///D:/Resilient_Task_Offloading/publication/QShield_Supplementary_Stats_v4.md).
7. **Live Publication Metadata Checks Prior to Submission:**
   - Confirm exact page limits, anonymous/double-blind rules, current Scopus Source List status, and updated Scimago/JCR quartiles directly against publisher portals at submission time.
