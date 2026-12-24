# Realistic Venue Assessment & Submission Guidance (`Q-Shield` v4)

## 1. Honest Readiness Profile
- **Core Strength:** Integration and joint 10-seed simulation evaluation of non-anticipative FIFO feasibility screening, infeasible waste-minimizing fallback, envelope-and-innovation trust gating, masked Double-DQN co-training, and decentralized EWMA capacity tracking; explicit bug isolation (`Nominal-QECO-Fixed` vs. legacy `Original QECO`), closed-form energy break-even validation, $5.2$\,GHz PHY/MAC fading + beacon-drop tests, model-mismatch sweeps, and multi-server zero-shot projection scaling.
- **Hard Submission Constraints:**
  1. **Simulation-Only Validation:** No physical RF testbed (Wi-Fi 6 / private 5G URLLC) and no bare-metal MCU/RTOS timing/energy measurements (only host-CPU profiling + analytical upper-bound MCU estimates).
  2. **Traffic Proxy & Synthetic Indoor PV:** `Branch A1` maps wired factory captures via $C_{\mathrm{eff}}(M)=14\max(M^{-\alpha},0.25)$; raw `day2` factory traces are not bundled; `Branch B2` indoor lighting curves are synthetic mathematical attenuations (`10%`, `2%`) of outdoor solar data.
  3. **Current Manuscript Length:** Currently ~13–14 IEEE two-column pages (suited to a full-length journal paper after tightening, or requiring aggressive condensation into 6–8 pages for an IEEE conference).

---

## 2. Recommended Target Conferences (Realistic First Submission Path)
*Why start at an IEEE Industrial Informatics / Communications conference?* Peer-reviewed IEEE conferences routinely accept rigorous simulation-only algorithmic contributions with thorough baselines and sensitivity studies when hardware prototypes are scoped cleanly to Limitations/Future Work, whereas Tier-1 IEEE Transactions increasingly expect either hardware-in-the-loop (HIL) validation or a tighter multi-cell theoretical theorem.

1. **IEEE International Conference on Industrial Informatics (INDIN)** — *Strongest thematic fit* (and notably the exact venue of the underlying UCLM EH dataset [Kuzman et al., 2019]).
   - **Fit:** Core IIoT + edge intelligence + resilience scope; welcomes safe/resilient control and energy-aware IIoT offloading.
   - **Preparation Needed:** Condense current manuscript to **6 IEEE double-column pages** (up to 8 with over-length page fee depending on annual CFP; verify exact page cap in current CFP), moving full exploratory `F7` FDR tables and secondary sensitivity sweeps to code/online supplement.
2. **IEEE International Conference on Emerging Technologies and Factory Automation (ETFA)** — *Strong thematic fit*.
   - **Fit:** Industrial networks, edge/fog computing, and smart-factory resilience; simulation + empirical trace-driven studies are well within scope when framed as decision-time edge scheduling.
   - **Preparation Needed:** Trim to **6–8 pages** per annual track CFP (Regular vs. Work-in-Progress) and highlight the `a_day1`/`s_day1` factory stress framing alongside `Branch A2`.
3. **IEEE Workshop on Factory Communication Systems (WFCS)** or **IEEE Globecom / ICC (IoT & Sensor Networks / Edge Computing track)** — *Good secondary conference fit*.
   - **Fit:** `WFCS` fits real-time industrial wireless/MAC + deadline reliability; `Globecom/ICC` fit the $5.2$\,GHz PHY/MAC fading + Lyapunov-DPP/CMDP/Safe-RL comparison.
   - **Preparation Needed:** **6 pages** strict (check CFP); for `WFCS`, emphasize deadline-violation reduction and $5.2$\,GHz interference/beacon-drop resilience over the solar EH appendix.

---

## 3. Recommended Journal Tiers (After Tightening or Hardware Extension)

### Tier A — Realistic Mid-Tier / Solid Q2–Q3 Scopus-Indexed Journals (Simulation-Friendly When Strictly Audited)
*Note: Journal quartiles (Q1/Q2/Q3) and Clarivate JCR rankings shift annually by subject category. Always verify the live Scopus Source List and current Scimago/JCR quartile directly before submission.*

1. **Computer Networks (Elsevier)** or **Ad Hoc Networks (Elsevier)** or **Journal of Systems Architecture (Elsevier)**
   - **Fit:** Several foundational baselines and the smart-factory dataset paper (`Brenner2024`, `Islam2021`) appear in these venues; receptive to thorough trace-driven and simulation-based edge/wireless offloading architectures with extensive sensitivity and statistical rigor (12–15 pages acceptable).
   - **Risk:** Reviewers at *Computer Networks* may scrutinize the wired-factory-to-wireless proxy; our explicit $\alpha$-sensitivity sweep, model-mismatch tests, and `Branch A2` stochastic $5.2$\,GHz PHY/MAC validation directly mitigate that objection.
2. **Internet of Things (Elsevier)** or **IEEE Access**
   - **Fit:** Broad IoT + ML integration scope; accepts rigorous simulation + statistical validation papers (~12–14 pages), explicitly welcomes open reproducibility packages.
   - **Caveat:** *IEEE Access* carries an open-access APC (~$1,950+ USD — check current fee); verify institutional funding before selecting OA venues.

### Tier B — Aspirational Flagship IIoT Journals (Higher Rejection Risk Without Hardware Testbed)
1. **IEEE Internet of Things Journal (IEEE IoT-J)** or **IEEE Transactions on Industrial Informatics (TII)** or **IEEE Transactions on Network Science and Engineering (TNSE)** (note original QECO appeared in `TNSE`)
   - **Fit:** High alignment in topic (`QECO2025`, `Wang2024_CMDP`, `Wu2021`, `Deng2023`, `Qin2021` all published here), and `TNSE` / `IoT-J` sometimes accept pure algorithmic/simulation studies if mathematical rigor and empirical separation are strong.
   - **Honest Risk Assessment:** **High desk-reject / Major-Revision risk for *IEEE TII* without real RF/embedded testbed measurements** (TII strongly favors physical industrial hardware-in-the-loop deployments). For *IEEE IoT-J* or *IEEE TNSE*, submission is defensible **only** if all simulation-only boundaries, `Nominal-QECO-Fixed` gains, and negative/trade-off results (Binary-SafeRL High-stress violations, no formal worst-case LTL guarantee, Stage 1 top-2 projection scope) remain transparently disclosed as in `v4`—and adding a minimal Raspberry Pi / Jetson / STM32 timing benchmark in future work would substantially raise acceptance odds.

---

## 4. Venues & Practices to Avoid
- **Avoid predatory or borderline mega-MDPI/unindexed venues** that do not appear in the active Scopus Source List or charge rapid APCs with superficial peer review (note: some MDPI journals such as *Sensors* / *Electronics* are Scopus-indexed, while quality/reputation varies sharply across institutions—confirm departmental/university whitelist policies before submitting).
- **Do not submit as-is to formal Safe-RL theory venues (e.g., L4DC / NeurIPS Safety)** without formal probabilistic/worst-case CBF or PAC-Bayes guarantees; Q-Shield is an empirical **non-anticipative heuristic-plus-critic feasibility shield**, not a formally verified control barrier theorem.
