"""Verify all v3 and v4 evidence archives for mathematical, paired, and protocol consistency."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[1]
PUB = Path(__file__).resolve().parent
if str(PUB) not in sys.path:
    sys.path.insert(0, str(PUB))

import check_evidence_v3

EV4 = PUB / "evidence_v4"


def _verify_stat_block(block: dict, ctx: str, *, require_paired: bool = False) -> None:
    n = int(block["n"])
    assert n == 10, f"{ctx}: expected n=10, got {n}"
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
    ci_hw = 0.5 * (block["ci95"][1] - block["ci95"][0])
    assert abs(ci_hw - t_crit * block["se"]) < 1e-8, f"{ctx}: CI half-width mismatch"
    if require_paired:
        if block.get("t_stat") is not None and block["se"] > 1e-12:
            assert abs(block["t_stat"] - block["mean"] / block["se"]) < 1e-8, f"{ctx}: t_stat mismatch"
            assert abs(block["cohens_dz"] - block["mean"] / block["sd"]) < 1e-8, f"{ctx}: dz mismatch"
        assert block["exact_signflip_p"] >= (2.0 / (2 ** n)) - 1e-12, f"{ctx}: impossible sign-flip p"


def verify_v4() -> int:
    # 1. Verify full archived v3 suite first
    check_evidence_v3.main()

    required = [
        "eh_qshield_controlled_ablation_v4.json",
        "model_mismatch_robustness_v4.json",
        "proxy_and_power_sensitivity_v4.json",
        "external_edf_baseline_v4.json",
        "wireless_scalability_and_cpu_audit_v4.json",
    ]
    for fn in required:
        p = EV4 / fn
        assert p.exists(), f"Missing v4 evidence file: {p}"

    checked = 0
    # EH Controlled Ablation + R_int=0.30 check
    eh4 = json.loads((EV4 / "eh_qshield_controlled_ablation_v4.json").read_text(encoding="utf-8"))
    for start in ("DayStart", "NightStart"):
        for prof in ("Outdoor_100pct", "Synthetic_Indoor_10pct", "Synthetic_Indoor_2pct"):
            assert "r_int_0.30" in eh4["eno_72h_r_int_audit"][start][prof]
            assert "r_int_0.15" in eh4["eno_72h_r_int_audit"][start][prof]
    for reg, tiers in eh4["branch_b1_noneh_cotrained_paired"].items():
        for st, comps in tiers.items():
            for cname, mdict in comps.items():
                for mname, blk in mdict.items():
                    _verify_stat_block(blk, f"B1:{reg}:{st}:{cname}:{mname}", require_paired=True)
                    checked += 1
    for prof, tiers in eh4["branch_b2_noneh_cotrained_paired"].items():
        for st, comps in tiers.items():
            for cname, mdict in comps.items():
                for mname, blk in mdict.items():
                    _verify_stat_block(blk, f"B2:{prof}:{st}:{cname}:{mname}", require_paired=True)
                    checked += 1

    # Model Mismatch
    mm = json.loads((EV4 / "model_mismatch_robustness_v4.json").read_text(encoding="utf-8"))
    for mtype, labels in mm["summary"].items():
        for lbl, tiers in labels.items():
            for st, pols in tiers.items():
                for pol, mdict in pols.items():
                    for mname, blk in mdict.items():
                        _verify_stat_block(blk, f"MM:{mtype}:{lbl}:{st}:{pol}:{mname}")
                        checked += 1

    # Proxy & Power Sensitivity
    pp = json.loads((EV4 / "proxy_and_power_sensitivity_v4.json").read_text(encoding="utf-8"))
    for tr, alphas in pp["alpha_sweep"].items():
        for ak, pols in alphas.items():
            for pol, mdict in pols.items():
                for mname, blk in mdict.items():
                    _verify_stat_block(blk, f"Alpha:{tr}:{ak}:{pol}:{mname}")
                    checked += 1
    for pname, pdict in pp["power_profile_sweep"].items():
        for st, pols in pdict["tiers"].items():
            for pol, mdict in pols.items():
                for mname, blk in mdict.items():
                    _verify_stat_block(blk, f"Power:{pname}:{st}:{pol}:{mname}")
                    checked += 1

    # External EDF Baseline
    edf = json.loads((EV4 / "external_edf_baseline_v4.json").read_text(encoding="utf-8"))
    for st, comps in edf["paired_vs_qshield"].items():
        for cname, mdict in comps.items():
            for mname, blk in mdict.items():
                _verify_stat_block(blk, f"EDF:{st}:{cname}:{mname}", require_paired=True)
                checked += 1

    # Wireless / Scalability Paired Audit
    ws = json.loads((EV4 / "wireless_scalability_and_cpu_audit_v4.json").read_text(encoding="utf-8"))
    for sect, cfgs in ws["scalability_workload_paired"].items():
        for cfg, tiers in cfgs.items():
            for st, comps in tiers.items():
                for cname, mdict in comps.items():
                    for mname, blk in mdict.items():
                        _verify_stat_block(blk, f"WS:{sect}:{cfg}:{st}:{cname}:{mname}", require_paired=True)
                        assert "holm_sf_subfamily_p" in blk
                        checked += 1

    print(f"CHECK_EVIDENCE_V4 PASS: verified {checked} v4 summary/paired blocks alongside all 1232 v3 blocks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(verify_v4())
