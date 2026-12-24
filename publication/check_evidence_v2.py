"""Automated mathematical & statistical integrity audit for all v2 evidence artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "publication" / "evidence_v2"


def verify_paired_block(block: dict, label: str, expected_n: int = 10) -> None:
    n = block["n"]
    assert n == expected_n, f"{label}: expected n={expected_n}, got {n}"
    vals = np.asarray(block["seed_means"], dtype=float)
    assert len(vals) == n and np.all(np.isfinite(vals)), f"{label}: non-finite seed_means"
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
    assert abs(block["mean"] - m) < 1e-9, f"{label}: mean mismatch"
    assert abs(block["sd"] - sd) < 1e-9, f"{label}: sd mismatch"
    assert abs(block["ci95"][0] - (m - t_crit * se)) < 1e-9, f"{label}: CI low mismatch"
    assert abs(block["ci95"][1] - (m + t_crit * se)) < 1e-9, f"{label}: CI high mismatch"
    if se > 1e-15:
        expected_t = m / se
        assert abs(block["t_stat"] - expected_t) < 1e-9, f"{label}: t_stat mismatch ({block['t_stat']} vs {expected_t})"
    assert 0.0 < block["exact_signflip_p"] <= 1.0, f"{label}: invalid exact_signflip_p"


def main() -> None:
    stress = json.loads((EVID / "unified_stress_benchmark_10seed.json").read_text(encoding="utf-8"))
    sweep = json.loads((EVID / "capacity_sweep_15pt.json").read_text(encoding="utf-8"))
    dyn = json.loads((EVID / "dynamic_traffic_trace_10seed.json").read_text(encoding="utf-8"))
    eh = json.loads((EVID / "eh_v3_10seed_stratified.json").read_text(encoding="utf-8"))
    eno = json.loads((EVID / "eh_duty_cycle_eno_72h.json").read_text(encoding="utf-8"))
    asr_path = EVID / "qshield_ablation_sensitivity_robustness.json"
    asr = json.loads(asr_path.read_text(encoding="utf-8")) if asr_path.exists() else None

    # 1. Verify unified stress paired comparisons
    n_checks = 0
    for st, comps in stress["paired_comparisons"].items():
        for cname, metrics in comps.items():
            for m, blk in metrics.items():
                verify_paired_block(blk, f"stress:{st}:{cname}:{m}", expected_n=10)
                n_checks += 1

    # 2. Verify dynamic trace paired comparisons
    for tr, comps in dyn["paired_comparisons"].items():
        for cname, metrics in comps.items():
            for m, blk in metrics.items():
                verify_paired_block(blk, f"dyn:{tr}:{cname}:{m}", expected_n=10)
                n_checks += 1

    # 3. Verify EH v3 10-seed paired comparisons (prevents Table XI discrepancy!)
    for reg, rdata in eh["regimes"].items():
        for st, comps in rdata["paired_comparisons"].items():
            for cname, metrics in comps.items():
                for m, blk in metrics.items():
                    verify_paired_block(blk, f"eh:{reg}:{st}:{cname}:{m}", expected_n=10)
                    n_checks += 1

    # 3b. Verify ablation & robustness paired comparisons
    if asr is not None:
        for st, comps in asr["ablation_ladder"]["incremental_deltas"].items():
            for cname, metrics in comps.items():
                for m, blk in metrics.items():
                    verify_paired_block(blk, f"abl:{st}:{cname}:{m}", expected_n=10)
                    n_checks += 1
        for rname in ("R1_StepDrop", "R3_AdversarialOsc"):
            for k, val in asr["robustness"][rname].items():
                if k.startswith("paired_"):
                    for m, blk in val.items():
                        verify_paired_block(blk, f"rob:{rname}:{k}:{m}", expected_n=10)
                        n_checks += 1

    # 4. Verify non-degeneracy of EH-QECO v3 (offloading > 25%, violations < 25% at Normal)
    nom_norm = eh["regimes"]["nominal_2000mAh_50soc"]["summary"]["Normal"]["EH_v3_Enabled"]
    assert nom_norm["offloaded_fraction"]["mean"] > 0.25, "EH-QECO v3 offload ratio too low (degenerate)!"
    assert nom_norm["deadline_violation_fraction"]["mean"] < 0.20, "EH-QECO v3 violation rate too high (degenerate)!"

    # 5. Verify Q-Shield (both Zero-Retrain and Co-Trained) beats Greedy-Rule on J/completed task and violations across Normal/Medium/High
    qs_key = "Q_Shield_CoTrained" if "Q_Shield_CoTrained" in stress["summary"]["Normal"] else "Q_Shield_Full"
    for st in ("Normal", "Medium", "High"):
        qs = stress["summary"][st][qs_key]
        gr = stress["summary"][st]["Greedy_Rule"]
        assert qs["ue_energy_per_completed_task_j"]["mean"] < gr["ue_energy_per_completed_task_j"]["mean"], (
            f"{st}: {qs_key} did not beat Greedy on J/completed!"
        )
        assert qs["deadline_violation_fraction"]["mean"] < gr["deadline_violation_fraction"]["mean"], (
            f"{st}: {qs_key} did not beat Greedy on violations!"
        )
        if "Q_Shield_Full" in stress["summary"][st]:
            qz = stress["summary"][st]["Q_Shield_Full"]
            assert qz["ue_energy_per_completed_task_j"]["mean"] < gr["ue_energy_per_completed_task_j"]["mean"], (
                f"{st}: Q_Shield_Full did not beat Greedy on J/completed!"
            )
            assert qz["deadline_violation_fraction"]["mean"] < gr["deadline_violation_fraction"]["mean"], (
                f"{st}: Q_Shield_Full did not beat Greedy on violations!"
            )

    # 6. Verify 15-point capacity sweep and 72h ENO duty-cycle results exist
    assert len(sweep["sweep"]) == 15
    assert eno["horizon_hours"] == 72

    print(f"ALL EVIDENCE V2 CHECKS PASSED ({n_checks} paired statistical blocks verified to <1e-9 precision)!")


if __name__ == "__main__":
    main()
