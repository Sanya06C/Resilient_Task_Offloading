# Q-Shield v5.1 Supplementary Statistical Audit, Validation Sweep, and EWMA Archive

This supplement ships with the submission alongside [QShield_Manuscript_v5.pdf](file:///D:/Resilient_Task_Offloading/publication/QShield_Manuscript_v5.pdf) and reproduces cleanly via `python publication/reproduce_all_v5.py --verify-only` and [recomputed_stats_v5.json](file:///D:/Resilient_Task_Offloading/publication/evidence_v5/recomputed_stats_v5.json).

---

## 1. Fresh Disjoint Seeds, Checkpoint Scope & Pre-Run Protocol Lock

- **Trained Checkpoints vs. Workload Seeds:** Each DRL policy family consists of `10` independently trained neural networks (or legacy `Original QECO`'s 20-UE LSTM cache). Static confirmatory evaluations run `n = 25` fresh disjoint workload seeds (`{30001, 30102, ..., 32425}` $\times 20$ episodes = `500` episodes/tier) cycled across the `10` trained checkpoints (`seed_idx mod 10`), capturing workload variance over the 10-network ensemble.
- **Fresh Unseen Auxiliary Seeds (`FRESH_AUX_10 = {40001..40910}`):** Dynamic bursts, 5.2 GHz PHY/MAC, parametric/structural/stale mismatch, hardware power sensitivity, scalability/arrival/deadline sweeps, and $\alpha$-sweeps were re-executed on `10` completely unseen seeds (`40001, 40102, ..., 40910` $\times 20$ episodes/seed), disjoint from prior `v3`/`v4` `{1101..1010}` and validation `{9001..9010}` seeds.
- **Pre-Run Git Lock:** Following the initial `2026-12-20` `n=25` static run, the expanded $m_{\mathrm{conf}}=24$ confirmatory definition (adding `Greedy-Rule + Waste-Min`), `FRESH_AUX_10` seed vector, and matched-backbone Pareto script were committed and tagged locally at **`v5.1-pre-fresh-aux-lock`** (`0eef0b1`, `2026-12-22 02:28:35 +0530`) prior to executing `run_v5_fresh_aux.py`.

---

## 2. Disjoint 10-Seed Validation Hyperparameter Audit (`{9001..9010}`)

Archived in `static_fresh25_confirmatory_v5.json` (`validation_10seed_summary`, 20 episodes/seed):

| Config (Co-Trained `10` Val. Seeds) | Medium $\bar{E}_{\mathrm{comp}}$ (J/task) | Medium $V_{\mathrm{viol}}$ (\%) | High $\bar{E}_{\mathrm{comp}}$ (J/task) | High $V_{\mathrm{viol}}$ (\%) |
|---|---|---|---|---|
| `Default_Lock` ($\gamma_{\mathrm{in}}=0.38, \lambda_{\mathrm{bal}}=0.06, \lambda_s=0, \eta_{\mathrm{blk}}=0.04$) | `0.9596` | `10.38%` | `1.0981` | `20.53%` |
| `Gamma_0.00` ($\gamma_{\mathrm{in}}=0.00$) | `0.9485` | `11.03%` | `1.0930` | `22.89%` |
| `Gamma_0.20` ($\gamma_{\mathrm{in}}=0.20$) | `0.9519` | `10.38%` | `1.0923` | `21.74%` |
| `Gamma_0.55` ($\gamma_{\mathrm{in}}=0.55$) | `0.9612` | `10.32%` | `1.1063` | `20.23%` |
| `Slack_0.08` ($\lambda_{\mathrm{slack}}=0.08$) | `0.9595` | `10.35%` | `1.0988` | `20.49%` |
| `NoBalance` ($\lambda_{\mathrm{bal}}=0.00$) | `0.9597` | `10.38%` | `1.0983` | `20.50%` |
| `NoEtaBlock` ($\eta_{\mathrm{blk}}=0.00$) | `0.9597` | `10.39%` | `1.0986` | `20.56%` |

---

## 3. Confirmatory (`m_conf = 24`) & Full `F1` (`m = 352`) Audit (`n = 25`)

- **Primary Confirmatory Family (`m_conf = 24`):** `Co-Trained Q-Shield` vs. `Nominal-QECO-Fixed`, `Stress-QECO-Aligned`, `Greedy-Rule`, `Greedy-Rule + Waste-Min`, `Binary-SafeRL`, and `Q-Shield No-Q Aligned` across `{Medium, High}` $\times$ `{E_comp, V_viol}` under exact $2^{25}$ sign-flip Holm ($\min p_{\mathrm{sf}} = 5.9605 \times 10^{-8}$, $\min p_{\mathrm{H,24,sf}} = 1.43 \times 10^{-6}$):
  - **`24 / 24` reach significance ($\max p_{\mathrm{H,24,sf}} = 0.0002$):** **`19 / 24` favor `Co-Trained Q-Shield`**; **`5 / 24` favor comparators**:
    1. Medium vs. `Greedy-Rule + Waste-Min` ($\bar{E}_{\mathrm{comp}}$): `+0.0095 [+0.0069, +0.0121]` J/task (`Greedy+WM` lower energy; Co-Trained saves `-0.77 pp` violations).
    2. High vs. `Greedy-Rule + Waste-Min` ($\bar{E}_{\mathrm{comp}}$): `+0.0068 [+0.0054, +0.0082]` J/task (`Greedy+WM` lower energy; Co-Trained saves `-2.26 pp` violations).
    3. Medium vs. `Q-Shield No-Q Aligned` ($\bar{E}_{\mathrm{comp}}$): `+0.0106 [+0.0081, +0.0131]` J/task.
    4. High vs. `Q-Shield No-Q Aligned` ($\bar{E}_{\mathrm{comp}}$): `+0.0081 [+0.0065, +0.0096]` J/task.
    5. High vs. `Binary-SafeRL` ($V_{\mathrm{viol}}$): `+0.72 [+0.50, +0.94]` pp (`Binary-SafeRL` lower violations at `+0.0391 J/task` higher energy).
- **Exploratory `352`-Contrast `F1` Family:** `299 / 352` pass exact $2^{25}$ sign-flip Holm (`294 / 352` parametric-$t$) at $\alpha = 0.05$.

---

## 4. Archived Static Online-EWMA Rows (`n = 25` Fresh Seeds)

Static EWMA runs track constant tier capacity closely, differing from Oracle Table III values by `< 0.002` J/task and `< 0.03` pp (`static_fresh25_confirmatory_v5.json`):

| Tier | Policy (Online EWMA) | $\bar{E}_{\mathrm{comp}}$ (J/task) | $\bar{E}_{\mathrm{arr}}$ (J/task) | $V_{\mathrm{viol}}$ (\%) |
|---|---|---|---|---|
| **Normal (`14.0`)** | `Greedy-Rule (EWMA)` | `0.7094 ± 0.0061` | `0.661` | `6.87 ± 0.47` |
| **Normal (`14.0`)** | `Stress-QECO-Aligned (EWMA)` | `0.7236 ± 0.0185` | `0.691` | `4.51 ± 1.91` |
| **Normal (`14.0`)** | `Q-Shield Zero-Retrain (EWMA)` | `0.6931 ± 0.0046` | `0.660` | `4.70 ± 0.33` |
| **Normal (`14.0`)** | `Q-Shield Co-Trained (EWMA)` | `0.6962 ± 0.0091` | `0.665` | `4.50 ± 0.81` |
| **Medium (`8.49`)** | `Greedy-Rule (EWMA)` | `0.9672 ± 0.0067` | `0.850` | `12.13 ± 0.52` |
| **Medium (`8.49`)** | `Stress-QECO-Aligned (EWMA)` | `0.9996 ± 0.0148` | `0.870` | `12.94 ± 1.45` |
| **Medium (`8.49`)** | `Q-Shield Zero-Retrain (EWMA)` | `0.9441 ± 0.0060` | `0.845` | `10.51 ± 0.45` |
| **Medium (`8.49`)** | `Q-Shield Co-Trained (EWMA)` | `0.9617 ± 0.0083` | `0.861` | `10.44 ± 0.55` |
| **High (`6.33`)** | `Greedy-Rule (EWMA)` | `1.1126 ± 0.0083` | `0.845` | `24.05 ± 0.51` |
| **High (`6.33`)** | `Stress-QECO-Aligned (EWMA)` | `1.1423 ± 0.0126` | `0.884` | `22.61 ± 1.49` |
| **High (`6.33`)** | `Q-Shield Zero-Retrain (EWMA)` | `1.0919 ± 0.0080` | `0.844` | `22.74 ± 0.52` |
| **High (`6.33`)** | `Q-Shield Co-Trained (EWMA)` | `1.1020 ± 0.0080` | `0.874` | `20.69 ± 0.52` |
| **Extreme-OOD (`4.50`)** | `Greedy-Rule (EWMA)` | `1.1970 ± 0.0100` | `0.771` | `35.60 ± 0.53` |
| **Extreme-OOD (`4.50`)** | `Stress-QECO-Aligned (EWMA)` | `1.2668 ± 0.0255` | `0.835` | `34.10 ± 3.11` |
| **Extreme-OOD (`4.50`)** | `Q-Shield Zero-Retrain (EWMA)` | `1.1832 ± 0.0094` | `0.772` | `34.77 ± 0.54` |
| **Extreme-OOD (`4.50`)** | `Q-Shield Co-Trained (EWMA)` | `1.1850 ± 0.0095` | `0.772` | `34.86 ± 0.55` |
