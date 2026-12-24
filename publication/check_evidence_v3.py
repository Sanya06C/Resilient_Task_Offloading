"""Automated mathematical & statistical integrity verifier for all v3 evidence artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from publication.stats_v3 import benjamini_hochberg, holm_bonferroni

EVID = ROOT / "publication" / "evidence_v3"


def verify_seed_block(block: dict, label: str, expected_n: int = 10) -> None:
    assert block["n"] == expected_n, f"{label}: n={block['n']} != {expected_n}"
    vals = np.asarray(block["seed_means"], dtype=float)
    assert len(vals) == expected_n and np.all(np.isfinite(vals)), f"{label}: non-finite seed_means"
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    se = sd / math.sqrt(expected_n)
    t_crit = float(sp_stats.t.ppf(0.975, df=expected_n - 1))
    assert abs(block["mean"] - m) < 1e-9, f"{label}: mean mismatch"
    assert abs(block["sd"] - sd) < 1e-9, f"{label}: sd mismatch"
    assert abs(block["se"] - se) < 1e-9, f"{label}: se mismatch"
    assert abs(block["ci95"][0] - (m - t_crit * se)) < 1e-9, f"{label}: CI low mismatch"
    assert abs(block["ci95"][1] - (m + t_crit * se)) < 1e-9, f"{label}: CI high mismatch"


def verify_paired_block(block: dict, label: str, expected_n: int = 10) -> None:
    verify_seed_block(block, label, expected_n=expected_n)
    m, sd, se = block["mean"], block["sd"], block["se"]
    if sd > 1e-15:
        assert abs(block["cohens_dz"] - (m / sd)) < 1e-9, f"{label}: cohens_dz mismatch"
    if se > 1e-15:
        expected_t = m / se
        expected_tp = float(2.0 * sp_stats.t.sf(abs(expected_t), df=expected_n - 1))
        assert abs(block["t_stat"] - expected_t) < 1e-9, f"{label}: t_stat mismatch"
        assert abs(block["parametric_p"] - expected_tp) < 1e-9, f"{label}: parametric_p mismatch"
    assert 0.0 < block["exact_signflip_p"] <= 1.0, f"{label}: invalid exact_signflip_p"
    for key in ("p_holm_signflip", "q_bh_signflip", "p_holm_t", "q_bh_t", "q_bh_global_signflip", "q_bh_global_t"):
        assert key in block and np.isfinite(block[key]), f"{label}: missing/non-finite {key}"


def verify_family_adjustments(blocks: list[dict], fam_label: str) -> None:
    sf_ps = [b["exact_signflip_p"] for b in blocks]
    t_ps = [b["parametric_p"] if b.get("parametric_p") is not None else b["exact_signflip_p"] for b in blocks]
    hsf = holm_bonferroni(sf_ps)
    qsf = benjamini_hochberg(sf_ps)
    ht = holm_bonferroni(t_ps)
    qt = benjamini_hochberg(t_ps)
    for b, a1, a2, a3, a4 in zip(blocks, hsf, qsf, ht, qt):
        assert abs(b["p_holm_signflip"] - a1) < 1e-9, f"{fam_label}: p_holm_signflip mismatch"
        assert abs(b["q_bh_signflip"] - a2) < 1e-9, f"{fam_label}: q_bh_signflip mismatch"
        assert abs(b["p_holm_t"] - a3) < 1e-9, f"{fam_label}: p_holm_t mismatch"
        assert abs(b["q_bh_t"] - a4) < 1e-9, f"{fam_label}: q_bh_t mismatch"


def main() -> None:
    stress = json.loads((EVID / "unified_stress_benchmark_10seed_v3.json").read_text(encoding="utf-8"))
    sweep = json.loads((EVID / "capacity_sweep_15pt_v3.json").read_text(encoding="utf-8"))
    dyn = json.loads((EVID / "dynamic_traffic_trace_10seed_v3.json").read_text(encoding="utf-8"))
    asr = json.loads((EVID / "qshield_ablation_sensitivity_robustness_v3.json").read_text(encoding="utf-8"))
    eh = json.loads((EVID / "eh_v3_10seed_stratified_v3.json").read_text(encoding="utf-8"))
    eno = json.loads((EVID / "eh_duty_cycle_eno_72h.json").read_text(encoding="utf-8"))
    phy = json.loads((EVID / "phy_mac_validation_10seed_v3.json").read_text(encoding="utf-8"))
    b2 = json.loads((EVID / "nonideal_eh_sensitivity_v3.json").read_text(encoding="utf-8"))
    scale = json.loads((EVID / "scalability_workload_v3.json").read_text(encoding="utf-8"))
    foot = json.loads((EVID / "compute_footprint_audit.json").read_text(encoding="utf-8"))
    gfdr = json.loads((EVID / "global_fdr_summary.json").read_text(encoding="utf-8"))

    all_blocks = []
    n_checks = 0

    # 1. Static stress (F1)
    assert len(stress["policies"]) == 21
    for st, comps in stress["paired_comparisons"].items():
        by_metric = {}
        for cname, metrics in comps.items():
            for m, blk in metrics.items():
                verify_paired_block(blk, f"F1:{st}:{cname}:{m}")
                by_metric.setdefault(m, []).append(blk)
                all_blocks.append(blk)
                n_checks += 1
        for m, blist in by_metric.items():
            verify_family_adjustments(blist, f"F1:{st}:{m}")

    # 2. Dynamic traces (F2)
    assert set(dyn["summary"].keys()) == {"a_day1_validation_burst", "s_day1_validation_burst", "R1_StepDrop", "R3_AdversarialOsc"}
    for sc, comps in dyn["paired_comparisons"].items():
        by_metric = {}
        for cname, metrics in comps.items():
            for m, blk in metrics.items():
                verify_paired_block(blk, f"F2:{sc}:{cname}:{m}")
                by_metric.setdefault(m, []).append(blk)
                all_blocks.append(blk)
                n_checks += 1
        for m, blist in by_metric.items():
            verify_family_adjustments(blist, f"F2:{sc}:{m}")

    # 3. Ablation (F3) & exact reconciliations (<1e-12)
    for st, comps in asr["ablation_ladder"]["incremental_deltas"].items():
        by_metric = {}
        for cname, metrics in comps.items():
            for m, blk in metrics.items():
                verify_paired_block(blk, f"F3:{st}:{cname}:{m}")
                by_metric.setdefault(m, []).append(blk)
                all_blocks.append(blk)
                n_checks += 1
        for m, blist in by_metric.items():
            verify_family_adjustments(blist, f"F3:{st}:{m}")

        # Reconcile L3 == Q_Shield_NoQ_Aligned
        l3_j = asr["ablation_ladder"]["summary"][st]["L3_Plus_Edge_Balance"]["j_per_completed"]["mean"]
        noq_j = stress["summary"][st]["Q_Shield_NoQ_Aligned"]["ue_energy_per_completed_task_j"]["mean"]
        assert abs(l3_j - noq_j) < 1e-12, f"L3 vs Q_Shield_NoQ_Aligned mismatch at {st}: {l3_j} vs {noq_j}"

        # Reconcile L5 == Q_Shield_CoTrained
        l5_j = asr["ablation_ladder"]["summary"][st]["L5_CoTrained_QShield"]["j_per_completed"]["mean"]
        co_j = stress["summary"][st]["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["mean"]
        assert abs(l5_j - co_j) < 1e-12, f"L5 vs CoTrained mismatch at {st}: {l5_j} vs {co_j}"

        # Reconcile sensitivity sweep default gamma_in=0.38 == Table III CoTrained
        sens_g = [x for x in asr["hyperparameter_sensitivity"]["gamma_in_cotrained_envelope"][st] if abs(x["param"] - 0.38) < 1e-9][0]
        assert abs(sens_g["j_per_completed"]["mean"] - co_j) < 1e-12, f"gamma_in=0.38 mismatch at {st}"

    for st in ("Normal", "Medium", "High"):
        co_j = stress["summary"][st]["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["mean"]
        sens_ls = [x for x in asr["hyperparameter_sensitivity"]["lambda_slack"][st] if abs(x["param"] - 0.0) < 1e-9][0]
        sens_lb = [x for x in asr["hyperparameter_sensitivity"]["lambda_edge_balance"][st] if abs(x["param"] - 0.06) < 1e-9][0]
        assert abs(sens_ls["j_per_completed"]["mean"] - co_j) < 1e-12, f"lambda_slack=0 mismatch at {st}"
        assert abs(sens_lb["j_per_completed"]["mean"] - co_j) < 1e-12, f"lambda_edge_balance=0.06 mismatch at {st}"

    for st in ("Medium", "High"):
        co_j = stress["summary"][st]["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["mean"]
        r2_0 = [x for x in asr["robustness_sweeps"]["R2_NoisyCap"][st]["Q_Shield_CoTrained_Noisy"] if abs(x["sigma"] - 0.0) < 1e-9][0]
        assert abs(r2_0["j_per_completed"]["mean"] - co_j) < 1e-12, f"R2 sigma=0 mismatch at {st}"

    # 4. Branch B1 (F4) — all 6 blocks
    assert set(eh["regimes"].keys()) == {"nominal_2000mAh_50soc", "tight_reserve_500mAh_15soc"}
    for reg, rdata in eh["regimes"].items():
        assert set(rdata["summary"].keys()) == {"Normal", "Medium", "High"}
        for st, comps in rdata["paired_comparisons"].items():
            by_metric = {}
            for cname, metrics in comps.items():
                for m, blk in metrics.items():
                    verify_paired_block(blk, f"F4:{reg}:{st}:{cname}:{m}")
                    by_metric.setdefault(m, []).append(blk)
                    all_blocks.append(blk)
                    n_checks += 1
            for m, blist in by_metric.items():
                verify_family_adjustments(blist, f"F4:{reg}:{st}:{m}")

    # 5. Branch A2 PHY/MAC (F5)
    for tr, comps in phy["paired_comparisons"].items():
        by_metric = {}
        for cname, metrics in comps.items():
            for m, blk in metrics.items():
                verify_paired_block(blk, f"F5:{tr}:{cname}:{m}")
                by_metric.setdefault(m, []).append(blk)
                all_blocks.append(blk)
                n_checks += 1
        for m, blist in by_metric.items():
            verify_family_adjustments(blist, f"F5:{tr}:{m}")

    # 6. Branch B2 NonIdeal EH (F6)
    for prof, st_map in b2["paired_comparisons"].items():
        for st, comps in st_map.items():
            by_metric = {}
            for cname, metrics in comps.items():
                for m, blk in metrics.items():
                    verify_paired_block(blk, f"F6:{prof}:{st}:{cname}:{m}")
                    by_metric.setdefault(m, []).append(blk)
                    all_blocks.append(blk)
                    n_checks += 1
            for m, blist in by_metric.items():
                verify_family_adjustments(blist, f"F6:{prof}:{st}:{m}")

    # 7. Global FDR (F7)
    assert gfdr["m"] == len(all_blocks), f"Global FDR count mismatch: {gfdr['m']} vs {len(all_blocks)}"
    g_qsf = benjamini_hochberg([b["exact_signflip_p"] for b in all_blocks])
    g_qt = benjamini_hochberg([b["parametric_p"] if b.get("parametric_p") is not None else b["exact_signflip_p"] for b in all_blocks])
    for b, q1, q2 in zip(all_blocks, g_qsf, g_qt):
        assert abs(b["q_bh_global_signflip"] - q1) < 1e-9
        assert abs(b["q_bh_global_t"] - q2) < 1e-9

    # 8. Sweep, ENO, Scalability, Footprint checks
    assert len(sweep["sweep"]) == 15
    assert eno["horizon_hours"] == 72
    assert set(scale["summary"].keys()) == {"scale", "arrival", "deadline"}
    assert foot["model_footprints"]["CoTrained_QShield_and_StressQECO"]["params"] == 5060
    assert foot["model_footprints"]["CoTrained_QShield_and_StressQECO"]["float32_bytes"] == 20240

    print(f"ALL EVIDENCE V3 CHECKS PASSED ({n_checks} paired blocks verified to <1e-9; L3==NoQ_Aligned & sensitivity defaults <1e-12)!")


if __name__ == "__main__":
    main()
