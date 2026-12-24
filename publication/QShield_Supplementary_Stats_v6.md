# Q-Shield v6 Supplementary Statistical Audit, EWMA Archive, and Reproducibility

Companion supplement to [QShield_Manuscript_v6.pdf](file:///D:/Resilient_Task_Offloading/publication/QShield_Manuscript_v6.pdf), reproducible via `python publication/reproduce_all_v6.py --verify-only` and [recomputed_stats_v6.json](file:///D:/Resilient_Task_Offloading/publication/evidence_v6/recomputed_stats_v6.json).

---

## 1. Fresh Disjoint Seeds, Checkpoint Scope & Pre-Run Protocol Lock

- **Trained Checkpoints vs. Workload Seeds:** Each DRL policy family consists of `10` independently trained neural networks (or legacy `Original QECO`'s 20-UE LSTM cache). Static confirmatory evaluations run `n = 25` fresh disjoint workload seeds (`{30001, 30102, ..., 32425}` $\times 20$ episodes = `500` episodes/tier) cycled across the `10` trained checkpoints (`seed_idx mod 10`), capturing workload-realization variance over the 10-checkpoint ensemble.
- **Fresh Unseen Auxiliary Seeds (`FRESH_AUX_10 = {40001..40910}`):** Dynamic bursts, 5.2 GHz PHY/MAC, parametric/structural (SJF & adversarial LJF)/stale mismatch, hardware power sensitivity, scalability/arrival/deadline sweeps, and $\alpha$-sweeps were executed on `10` unseen seeds (`40001, 40102, ..., 40910` $\times 20$ episodes/seed), disjoint from prior `v3`/`v4` `{1101..1010}` and validation `{9001..9010}` seeds.
- **Pre-Run Git Lock:** The `m_conf = 24` confirmatory definition, `FRESH_AUX_10` seed vector, and matched-backbone Pareto script were committed and tagged locally at **`v5.1-pre-fresh-aux-lock`** (`0eef0b1`, `2026-12-22 02:28 +0530`). Targeted `v6` additions ([run_v6_targeted_additions.py](file:///D:/Resilient_Task_Offloading/run_v6_targeted_additions.py)) reuse the exact same locked seeds `FRESH_SEEDS_25` and `FRESH_AUX_10`.

---

## 2. Archived Static Online-EWMA Rows (`n = 25` Fresh Seeds)

All static EWMA policies (including `Zero-Retrain (Nom.-Fixed)` and `Greedy + Waste-Min`) track constant tier capacity within `< 0.003` J/task and `< 0.03` pp of Table III Oracle values (`static_fresh25_confirmatory_v5.json` + [v6_targeted_additions.json](file:///D:/Resilient_Task_Offloading/publication/evidence_v6/v6_targeted_additions.json)):

| Tier | Policy (Online EWMA) | $\bar{E}_{\mathrm{comp}}$ (J/task) | $V_{\mathrm{viol}}$ (\%) |
|---|---|---|---|
| **Normal (`14.0`)** | `Greedy-Rule (EWMA)` | `0.7094` | `6.87` |
| **Normal (`14.0`)** | `Greedy + Waste-Min (EWMA)` | `0.7033` | `6.55` |
| **Normal (`14.0`)** | `Zero-Retrain Nom.-Fixed (EWMA)` | `0.7015` | `6.13` |
| **Normal (`14.0`)** | `Zero-Retrain Orig. LSTM (EWMA)` | `0.6931` | `4.70` |
| **Normal (`14.0`)** | `Q-Shield Co-Trained (EWMA)` | `0.6962` | `4.50` |
| **Medium (`8.49`)** | `Greedy-Rule (EWMA)` | `0.9672` | `12.13` |
| **Medium (`8.49`)** | `Greedy + Waste-Min (EWMA)` | `0.9521` | `11.21` |
| **Medium (`8.49`)** | `Zero-Retrain Nom.-Fixed (EWMA)` | `0.9479` | `10.83` |
| **Medium (`8.49`)** | `Zero-Retrain Orig. LSTM (EWMA)` | `0.9441` | `10.51` |
| **Medium (`8.49`)** | `Q-Shield Co-Trained (EWMA)` | `0.9617` | `10.44` |
| **High (`6.33`)** | `Greedy-Rule (EWMA)` | `1.1126` | `24.05` |
| **High (`6.33`)** | `Greedy + Waste-Min (EWMA)` | `1.0953` | `22.95` |
| **High (`6.33`)** | `Zero-Retrain Nom.-Fixed (EWMA)` | `1.0947` | `22.88` |
| **High (`6.33`)** | `Zero-Retrain Orig. LSTM (EWMA)` | `1.0919` | `22.74` |
| **High (`6.33`)** | `Q-Shield Co-Trained (EWMA)` | `1.1020` | `20.69` |
| **Extreme-OOD (`4.50`)** | `Greedy-Rule (EWMA)` | `1.1970` | `35.60` |
| **Extreme-OOD (`4.50`)** | `Greedy + Waste-Min (EWMA)` | `1.1840` | `34.81` |
| **Extreme-OOD (`4.50`)** | `Zero-Retrain Nom.-Fixed (EWMA)` | `1.1841` | `34.82` |
| **Extreme-OOD (`4.50`)** | `Zero-Retrain Orig. LSTM (EWMA)` | `1.1832` | `34.77` |
| **Extreme-OOD (`4.50`)** | `Q-Shield Co-Trained (EWMA)` | `1.1850` | `34.86` |

---

## 3. Beacon-Blackout Diagnostics & Engineering Summary

Under `PHY_Dynamic_Burst` (`FRESH_AUX_10`), EWMA tracking holds violations nearly flat through $p_{\mathrm{drop}}=50\%$ (`35.28%` Co-Trained, `35.05%` Zero-Retrain Orig., `36.21%` Greedy-Rule vs. `39.48%` Stress-Aligned). Under $100\%$ AP beacon blackout ($p_{\mathrm{drop}}=1.0$), devices shifted onto local execution by transient interference dips (`tx_frac = 0`) receive zero recovery beacons, inducing **EWMA pessimism lock-in** and raising violations to `48.58%` (Co-Trained), `48.24%` (Zero-Retrain Orig.), and `48.79%` (Greedy-Rule) vs. `43.47%` (unshielded Stress-Aligned).
