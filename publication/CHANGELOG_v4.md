# Change Log (`Q-Shield` v3 -> v4 Revision)

All prior archives (`QShield_Final_Submission.*`, `QShield_Revised_IEEE.*`, `publication/evidence_v3/`, `publication/figures_v3/`, `publication/figures_v4/`, `publication/references_v2.bib`) remain completely untouched.

## 1. New Experiment & Verification Code
- Added [run_v4_remaining.py](file:///D:/Resilient_Task_Offloading/run_v4_remaining.py) and synced [run_v4_validation_additions.py](file:///D:/Resilient_Task_Offloading/run_v4_validation_additions.py) (`--smoke` verified; full suite executed) producing `publication/evidence_v4/*.json`:
  - `eh_qshield_controlled_ablation_v4.json` (standalone `NonEH_CoTrained_QShield` ablation + unified `r_int_ohm=0.30` vs `0.15` 72h ENO audit)
  - `model_mismatch_robustness_v4.json` (Stage 2 `C_edge`, power, concurrency, and 1–3 slot stale-queue mismatch tests)
  - `proxy_and_power_sensitivity_v4.json` (`alpha in {1/3, 0.5, 2/3, 1.0}` factory burst sweep & Low-TX / High-TX hardware power profiles)
  - `external_edf_baseline_v4.json` (zero-shared-code classical `EDFCrossoverHeuristic`)
  - `wireless_scalability_and_cpu_audit_v4.json` (`m=5` scalability/workload Holm tests, PHY/MAC paired CIs, live slot host-CPU timings, analytical Cortex-M4 bounds)
- Added [check_evidence_v4.py](file:///D:/Resilient_Task_Offloading/publication/check_evidence_v4.py), [recompute_v4_stats.py](file:///D:/Resilient_Task_Offloading/publication/recompute_v4_stats.py) (`recomputed_stats_v4.json`, plus auto-generated [generated_table5_v4.tex](file:///D:/Resilient_Task_Offloading/publication/generated_table5_v4.tex) and [generated_table6_v4.tex](file:///D:/Resilient_Task_Offloading/publication/generated_table6_v4.tex)), and [reproduce_all_v4.py](file:///D:/Resilient_Task_Offloading/publication/reproduce_all_v4.py) (`--verify-only`, `--full`, `--include-v3-phy`) for one-command `v3 + v4` verification, confirmatory `m=20` / global `352` / critic-vs-greedy (`Static m=14`, `Dynamic m=6`, `PHY/MAC m=12`) / mismatch statistical recomputation, and figure regeneration.

## 2. Figures (`publication/figures_v4plus/`)
- Added [generate_v4plus_figures.py](file:///D:/Resilient_Task_Offloading/publication/generate_v4plus_figures.py) outputting vector `.pdf` and raster `.png` (`fig1`–`fig10` + supplementary `figS1`).
- Updated Fig. 5 & Fig. 6 to feature `Nominal-QECO-Fixed`, `EDF-Crossover`, and explicit `Always-Local` SLA break-even markers; added mismatch bars (`fig7(d)`), EDF burst bars (`fig8`), and $\alpha$/power/scalability panels (`fig10`). Fixed legend/bar/label placement across `fig1`, `fig5`, `fig7`, `fig8`, `fig10`, and `figS1` after visual inspection.

## 3. Manuscript, Bibliography & Documentation (`publication/`)
- Created [QShield_Manuscript_v4.tex](file:///D:/Resilient_Task_Offloading/publication/QShield_Manuscript_v4.tex) and compiled [QShield_Manuscript_v4.pdf](file:///D:/Resilient_Task_Offloading/publication/QShield_Manuscript_v4.pdf) (`0` LaTeX errors, `0` overfull boxes, `0` undefined refs).
  - Scoped solar EH out of Title/RQs into Section VI-F (`Scoped Solar Energy-Harvesting Extension`) and Supplement based on negative/null marginal gains.
  - Elevated `Nominal-QECO-Fixed` as primary nominal baseline with explicit 3-stage gain decomposition (Table IV).
  - Reconciled `n=10` Holm–Bonferroni sub-family bounds (`m <= 25`), defined `causal` explicitly as `non-anticipative`, moved correlated `F7` (`1,232` BH-FDR) to Supplement, and synced host-CPU slot timings to `wireless_scalability_and_cpu_audit_v4.json`.
- Updated [references_v4.bib](file:///D:/Resilient_Task_Offloading/publication/references_v4.bib) with live-verified Crossref metadata (`Rahmaty et al.`) and uniform `Accessed: Dec. 17, 2026` notes on GitHub URLs.
- Added [QShield_Audit_And_Checklist_v4.md](file:///D:/Resilient_Task_Offloading/publication/QShield_Audit_And_Checklist_v4.md), [QShield_Supplementary_Stats_v4.md](file:///D:/Resilient_Task_Offloading/publication/QShield_Supplementary_Stats_v4.md), [QShield_Revised_Manuscript_v4.md](file:///D:/Resilient_Task_Offloading/publication/QShield_Revised_Manuscript_v4.md), [FEEDBACK_TO_FIX_TRACKER_v4.md](file:///D:/Resilient_Task_Offloading/publication/FEEDBACK_TO_FIX_TRACKER_v4.md), [UNRESOLVED_AND_BLOCKED_v4.md](file:///D:/Resilient_Task_Offloading/publication/UNRESOLVED_AND_BLOCKED_v4.md), [DATASET_PROVENANCE_v4.md](file:///D:/Resilient_Task_Offloading/publication/DATASET_PROVENANCE_v4.md), [VENUE_ASSESSMENT_v4.md](file:///D:/Resilient_Task_Offloading/publication/VENUE_ASSESSMENT_v4.md), and [requirements-v4-locked.txt](file:///D:/Resilient_Task_Offloading/publication/requirements-v4-locked.txt).
