"""Recompute v6 confirmatory (n=25, m_conf=24 locked) and expanded fresh exploratory
(n=25 & n=10) statistics, and deterministically generate Tables III--XI LaTeX files.

Sources (preserving v2--v5 archives untouched):
- publication/evidence_v5/static_fresh25_confirmatory_v5.json (n=25 fresh static + val10)
- publication/evidence_v5/normal_wastemin_extras_n25_v5.json (n=25 Normal EDF/Greedy/ZR-NomFix)
- publication/evidence_v5/matched_pareto_n25_v5.json (n=25 matched-backbone p_ret Pareto)
- publication/evidence_v5/auxiliary_fresh10_v5.json (n=10 fresh seeds {40001..40910})
- publication/evidence_v6/v6_targeted_additions.json (n=25 static EWMA + n=10 Dyn/PHY/LJF/Power/Scale for Greedy+WM & ZR-NomFix)
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
EV5 = ROOT / "evidence_v5"
EV6 = ROOT / "evidence_v6"

_SIGNS_10 = np.array(list(itertools.product([-1.0, 1.0], repeat=10)), dtype=np.float64)


def exact_signflip_p(diff: np.ndarray) -> float:
    n = len(diff)
    obs = abs(float(np.sum(diff)))
    if obs <= 1e-15 or float(np.max(np.abs(diff))) <= 1e-15:
        return 1.0
    tol = max(1e-12, 1e-12 * obs)
    if n <= 12:
        perms = np.abs(_SIGNS_10 @ diff)
        return float(np.mean(perms >= obs - tol))
    if n == 25:
        w0 = float(diff[0])
        s12 = (2 * ((np.arange(1 << 12)[:, None] >> np.arange(12)) & 1) - 1) @ diff[1:13]
        s12b = np.sort((2 * ((np.arange(1 << 12)[:, None] >> np.arange(12)) & 1) - 1) @ diff[13:25])
        hi = obs - tol - w0 - s12
        lo = -obs + tol - w0 - s12
        cnt = int(np.sum(4096 - np.searchsorted(s12b, hi, side="left") + np.searchsorted(s12b, lo, side="right")))
        return float(cnt / (1 << 24))
    raise ValueError(f"Unsupported sample size {n} for exact permutation")


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_stats_from_seeds(a: List[float], b: List[float], scale: float = 1.0) -> Dict:
    arr_a = np.asarray(a, dtype=np.float64) * scale
    arr_b = np.asarray(b, dtype=np.float64) * scale
    diff = arr_a - arr_b
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = mean_d - t_crit * se_d
    ci_hi = mean_d + t_crit * se_d
    dz = mean_d / sd_d if sd_d > 1e-15 else 0.0
    t_stat = mean_d / se_d if sd_d > 1e-15 else 0.0
    p_param = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if sd_d > 1e-15 else 1.0
    p_sf = exact_signflip_p(diff)
    return {
        "n": n,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95": [ci_lo, ci_hi],
        "cohens_dz": dz,
        "t_stat": t_stat,
        "parametric_p": p_param,
        "exact_signflip_p": p_sf,
    }


def _fmt_signed(val: float, dec: int = 4) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}{abs(val):.{dec}f}"


def _fmt_ci(ci: List[float], dec: int = 4) -> str:
    return f"$[{_fmt_signed(ci[0], dec)}, {_fmt_signed(ci[1], dec)}]$"


def _fmt_p_sci(p: float, threshold: float = 0.001) -> str:
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return rf"${mant:.1f}\!\times\!10^{{{exp}}}$"
    return f"${p:.4f}$"


def _fmt_p_holm(p: float, bold_sig: bool = True) -> str:
    s = _fmt_p_sci(p).strip("$")
    if bold_sig and p <= 0.05 + 1e-12:
        return rf"$\mathbf{{{s}}}$"
    return f"${s}$"


def _fmt_msd(block: Dict, scale: float = 1.0, dec: int = 4) -> str:
    return f"${block['mean']*scale:.{dec}f}\\pm{block['sd']*scale:.{dec}f}$"


def _fmt_msd_b(block: Dict, scale: float = 1.0, dec: int = 4) -> str:
    return rf"$\mathbf{{{block['mean']*scale:.{dec}f}\pm{block['sd']*scale:.{dec}f}}}$"


def main() -> None:
    EV6.mkdir(parents=True, exist_ok=True)
    st25 = json.loads((EV5 / "static_fresh25_confirmatory_v5.json").read_text(encoding="utf-8"))
    norm25 = json.loads((EV5 / "normal_wastemin_extras_n25_v5.json").read_text(encoding="utf-8"))
    for k, v in norm25["summary"]["Normal"].items():
        st25["summary"]["Normal"][k] = v

    par25 = json.loads((EV5 / "matched_pareto_n25_v5.json").read_text(encoding="utf-8"))
    aux10 = json.loads((EV5 / "auxiliary_fresh10_v5.json").read_text(encoding="utf-8"))
    v6add = json.loads((EV6 / "v6_targeted_additions.json").read_text(encoding="utf-8"))

    # Merge v6 additions cleanly into in-memory dicts for stats & table generation
    for st, pd in v6add["static_ewma_extras_n25"].items():
        st25["summary"][st].update(pd)
    for sc, pd in v6add["dynamic_extras_fresh10"].items():
        aux10["dynamic_summary"][sc].update(pd)
    for tr, pd in v6add["phy_mac_extras_fresh10"].items():
        aux10["phy_mac_summary"][tr].update(pd)
    for md, md_blk in v6add["mismatch_ljf_and_extras_fresh10"].items():
        aux10["mismatch_summary"].setdefault(md, {})
        for st in ("Medium", "High"):
            aux10["mismatch_summary"][md].setdefault(st, {}).update(md_blk[st])
    for pn, pd in v6add["power_extras_fresh10"].items():
        aux10["power_summary"][pn].update(pd)
    for grp, gblk in v6add["scale_workload_extras_fresh10"].items():
        for cfg, cblk in gblk.items():
            aux10["scale_workload_summary"][grp][cfg]["Medium"].update(cblk["Medium"])

    # ------------------------------------------------------------------
    # 1. Pre-specified Primary Confirmatory Family (m_conf=24; locked)
    # ------------------------------------------------------------------
    core_comparators = [
        ("Nominal_QECO_Fixed", "Nominal-QECO-Fixed"),
        ("Stress_QECO_Aligned", "Stress-QECO-Aligned"),
        ("Greedy_Rule", "Greedy-Rule (Oracle)"),
        ("Greedy_Rule_WasteMin", "Greedy-Rule + Waste-Min (Oracle)"),
        ("Binary_SafeRL", "Binary-SafeRL (Adapted)"),
        ("Q_Shield_NoQ_Aligned", "Q-Shield (No-Q Aligned)"),
    ]
    conf_rows = []
    for tier in ("Medium", "High"):
        for pk, pl in core_comparators:
            for met, sc, ml in (
                ("ue_energy_per_completed_task_j", 1.0, "E_comp"),
                ("deadline_violation_fraction", 100.0, "V_viol_pp"),
            ):
                res = paired_stats_from_seeds(
                    st25["summary"][tier]["Q_Shield_CoTrained"][met]["seed_means"],
                    st25["summary"][tier][pk][met]["seed_means"],
                    scale=sc,
                )
                res.update({
                    "tier": tier, "comparator": pk, "comparator_label": pl, "metric": ml,
                    "direction": "QShield_better" if res["mean_diff"] < 0 else "Comparator_better",
                })
                conf_rows.append(res)

    adj24_sf = holm_adjust([r["exact_signflip_p"] for r in conf_rows])
    adj24_t = holm_adjust([r["parametric_p"] for r in conf_rows])
    for r, psf, pt in zip(conf_rows, adj24_sf, adj24_t):
        r["holm_confirmatory_m24_sf_p"] = psf
        r["holm_confirmatory_m24_t_p"] = pt

    n_sig_24_sf = sum(1 for r in conf_rows if r["holm_confirmatory_m24_sf_p"] <= 0.05)
    n_qshield_fav = sum(1 for r in conf_rows if r["holm_confirmatory_m24_sf_p"] <= 0.05 and r["mean_diff"] < 0)
    n_comp_fav = sum(1 for r in conf_rows if r["holm_confirmatory_m24_sf_p"] <= 0.05 and r["mean_diff"] > 0)

    # ------------------------------------------------------------------
    # 2. Full 352-Contrast Static Audit on Fresh n=25 Seeds
    # ------------------------------------------------------------------
    f1_contrasts_22 = [
        ("Q_Shield_CoTrained", "Original_QECO"),
        ("Q_Shield_CoTrained", "Nominal_QECO_Fixed"),
        ("Q_Shield_CoTrained", "Always_Local"),
        ("Q_Shield_CoTrained", "EDF_Crossover"),
        ("Q_Shield_CoTrained", "Greedy_Rule"),
        ("Q_Shield_CoTrained", "Stress_QECO_Aligned"),
        ("Q_Shield_CoTrained", "CMDP_DRL"),
        ("Q_Shield_CoTrained", "Lyapunov_DPP"),
        ("Q_Shield_CoTrained", "Binary_SafeRL"),
        ("Q_Shield_CoTrained", "Q_Shield_NoQ_Aligned"),
        ("Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
        ("Q_Shield_CoTrained_EWMA", "Q_Shield_CoTrained"),
        ("Q_Shield_CoTrained_EWMA", "Greedy_Rule_EWMA"),
        ("Q_Shield_CoTrained_EWMA", "Stress_QECO_Aligned_EWMA"),
        ("Q_Shield_ZeroRetrain", "Original_QECO"),
        ("Q_Shield_ZeroRetrain", "Nominal_QECO_Fixed"),
        ("Q_Shield_ZeroRetrain", "Greedy_Rule"),
        ("Q_Shield_ZeroRetrain", "Q_Shield_NoQ_Aligned"),
        ("Q_Shield_ZeroRetrain_EWMA", "Q_Shield_ZeroRetrain"),
        ("Nominal_QECO_Fixed", "Original_QECO"),
        ("Stress_QECO_Aligned", "Nominal_QECO_Fixed"),
        ("Binary_SafeRL", "Stress_QECO_Aligned"),
    ]
    f1_metrics = [
        ("ue_energy_j", 1.0),
        ("ue_energy_per_completed_task_j", 1.0),
        ("wasted_ue_energy_fraction", 100.0),
        ("deadline_violation_fraction", 100.0),
    ]
    f1_rows_352 = []
    for tier in ("Normal", "Medium", "High", "Extreme_OOD"):
        for pa, pb in f1_contrasts_22:
            for met, sc in f1_metrics:
                st_r = paired_stats_from_seeds(
                    st25["summary"][tier][pa][met]["seed_means"],
                    st25["summary"][tier][pb][met]["seed_means"],
                    scale=sc,
                )
                st_r.update({"tier": tier, "pa": pa, "pb": pb, "metric": met})
                f1_rows_352.append(st_r)
    assert len(f1_rows_352) == 352
    h352_sf = holm_adjust([r["exact_signflip_p"] for r in f1_rows_352])
    h352_t = holm_adjust([r["parametric_p"] for r in f1_rows_352])
    for r, psf, pt in zip(f1_rows_352, h352_sf, h352_t):
        r["holm352_sf_p"] = psf
        r["holm352_t_p"] = pt

    f1_audit_352 = {
        "n_seeds": 25,
        "m_total": 352,
        "min_possible_signflip_p": 2.0 / (1 << 25),
        "min_possible_signflip_holm_352": 352 * (2.0 / (1 << 25)),
        "signflip_holm352_rejections_alpha05": int(sum(1 for p in h352_sf if p <= 0.05)),
        "parametric_t_holm352_rejections_alpha05": int(sum(1 for p in h352_t if p <= 0.05)),
        "confirmatory_m24_sig": n_sig_24_sf,
        "confirmatory_m24_qshield_favor": n_qshield_fav,
        "confirmatory_m24_comparator_favor": n_comp_fav,
    }
    f1_lookup = {(r["tier"], r["pa"], r["pb"], r["metric"]): r for r in f1_rows_352}

    # ------------------------------------------------------------------
    # 3. Exploratory n=25 Extras + Matched-Backbone Pareto Contrasts
    # ------------------------------------------------------------------
    exp_static = []
    for tier, pa, pb in (
        ("Normal", "Q_Shield_CoTrained", "Nominal_QECO_Fixed"),
        ("Medium", "Q_Shield_CoTrained", "EDF_Crossover"),
        ("Medium", "Q_Shield_CoTrained", "CMDP_DRL"),
        ("Medium", "Q_Shield_CoTrained", "Lyapunov_DPP"),
        ("High", "Q_Shield_CoTrained", "ZeroRetrain_On_NominalFixed"),
        ("High", "Q_Shield_CoTrained", "Q_Shield_ZeroRetrain"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Always_Local"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Stress_QECO_Aligned"),
        ("Extreme_OOD", "Q_Shield_CoTrained", "Binary_SafeRL"),
    ):
        row = {"tier": tier, "pa": pa, "pb": pb}
        for met, sc, key in (
            ("ue_energy_per_completed_task_j", 1.0, "E_comp"),
            ("ue_energy_per_arrived_task_j", 1.0, "E_arr"),
            ("deadline_violation_fraction", 100.0, "V_viol_pp"),
        ):
            r = paired_stats_from_seeds(st25["summary"][tier][pa][met]["seed_means"], st25["summary"][tier][pb][met]["seed_means"], scale=sc)
            if (tier, pa, pb, met) in f1_lookup:
                r["holm352_sf_p"] = f1_lookup[(tier, pa, pb, met)]["holm352_sf_p"]
            row[key] = r
        exp_static.append(row)

    pareto_paired = {}
    for st in ("High", "Extreme_OOD"):
        bs_al = par25["summary"][st]["StressAl_BinarySafeRL"]["1.00"]
        bs_co = par25["summary"][st]["CoTr_BinarySafeRL"]["1.00"]
        matched_pr = "0.50" if st == "High" else "0.65"
        qs_m = par25["summary"][st]["CoTr_QShield"][matched_pr]
        qs_1 = par25["summary"][st]["CoTr_QShield"]["1.00"]
        pareto_paired[st] = {
            "matched_p_ret": matched_pr,
            "CoTr_Matched_vs_StressAl_BinarySafeRL": {
                "E_comp": paired_stats_from_seeds(qs_m["ue_energy_per_completed_task_j"]["seed_means"], bs_al["ue_energy_per_completed_task_j"]["seed_means"], 1.0),
                "E_arr": paired_stats_from_seeds(qs_m["ue_energy_per_arrived_task_j"]["seed_means"], bs_al["ue_energy_per_arrived_task_j"]["seed_means"], 1.0),
                "V_viol_pp": paired_stats_from_seeds(qs_m["deadline_violation_fraction"]["seed_means"], bs_al["deadline_violation_fraction"]["seed_means"], 100.0),
            },
            "CoTr_p100_vs_CoTr_BinarySafeRL": {
                "E_comp": paired_stats_from_seeds(qs_1["ue_energy_per_completed_task_j"]["seed_means"], bs_co["ue_energy_per_completed_task_j"]["seed_means"], 1.0),
                "E_arr": paired_stats_from_seeds(qs_1["ue_energy_per_arrived_task_j"]["seed_means"], bs_co["ue_energy_per_arrived_task_j"]["seed_means"], 1.0),
                "V_viol_pp": paired_stats_from_seeds(qs_1["deadline_violation_fraction"]["seed_means"], bs_co["deadline_violation_fraction"]["seed_means"], 100.0),
            },
        }

    # ------------------------------------------------------------------
    # 4. Learned Critic Isolation (Non-redundant + Greedy+WM & ZR-NomFix!)
    # ------------------------------------------------------------------
    dyn10 = aux10["dynamic_summary"]
    phy10 = aux10["phy_mac_summary"]
    mm10 = aux10["mismatch_summary"]
    critic_rows = []
    # Static isolation focusing on Zero-Retrain (Nom.-Fixed) & Co-Trained vs Greedy+WM & Orig. LSTM
    for scen in ("Normal", "Medium", "High", "Extreme_OOD"):
        for pa, pb, desc in (
            ("ZeroRetrain_On_NominalFixed", "Greedy_Rule", "Zero-Retr. (Nom.-Fixed) vs. Greedy (Oracle)"),
            ("Q_Shield_CoTrained_EWMA", "Greedy_Rule_WasteMin_EWMA", "Co-Trained (EWMA) vs. Greedy+WM (EWMA)"),
            ("Q_Shield_CoTrained", "ZeroRetrain_On_NominalFixed", "Co-Trained vs. Zero-Retr. (Nom.-Fixed)"),
        ):
            row = {"domain": "Static", "scenario": scen, "pair": desc, "a": pa, "b": pb}
            for met, sc, key in (("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")):
                row[key] = paired_stats_from_seeds(st25["summary"][scen][pa][met]["seed_means"], st25["summary"][scen][pb][met]["seed_means"], scale=sc)
            critic_rows.append(row)
    for scen in ("Medium", "High"):
        for pa, pb, desc in (
            ("ZeroRetrain_On_NominalFixed", "Greedy_Rule_WasteMin", "Zero-Retr. (Nom.-Fix.) vs. Greedy+WM (Or.)"),
            ("ZeroRetrain_On_NominalFixed", "Q_Shield_NoQ_Aligned", "Zero-Retr. (Nom.-Fix.) vs. No-Q Aligned"),
        ):
            row = {"domain": "Static", "scenario": scen, "pair": desc, "a": pa, "b": pb}
            for met, sc, key in (("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")):
                row[key] = paired_stats_from_seeds(st25["summary"][scen][pa][met]["seed_means"], st25["summary"][scen][pb][met]["seed_means"], scale=sc)
            critic_rows.append(row)

    for dom_name, src, scen, pa, pb, desc in (
        ("Dynamic", dyn10, "a_day1_validation_burst", "ZeroRetrain_NomFixed_EWMA", "Greedy_WasteMin_EWMA", "Zero-Retr. (Nom., EWMA) vs. Greedy+WM (EWMA)"),
        ("Dynamic", dyn10, "a_day1_validation_burst", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", "Co-Trained (EWMA) vs. Greedy+WM (EWMA)"),
        ("Dynamic", dyn10, "R1_StepDrop", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", "Co-Trained (EWMA) vs. Greedy+WM (EWMA)"),
        ("Dynamic", dyn10, "R3_AdversarialOsc", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", "Co-Trained (EWMA) vs. Greedy+WM (EWMA)"),
        ("Dynamic", dyn10, "a_day1_validation_burst", "Q_Shield_CoTrained_EWMA", "ZeroRetrain_NomFixed_EWMA", "Co-Trained (EWMA) vs. Zero-Retr. (Nom., EWMA)"),
        ("PHY_MAC", phy10, "PHY_Medium", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", "Co-Trained (EWMA) vs. Greedy+WM (EWMA)"),
        ("PHY_MAC", phy10, "PHY_High", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", "Co-Trained (EWMA) vs. Greedy+WM (EWMA)"),
        ("PHY_MAC", phy10, "PHY_Dynamic_Burst", "Q_Shield_CoTrained_EWMA", "ZeroRetrain_NomFixed_EWMA", "Co-Trained (EWMA) vs. Zero-Retr. (Nom., EWMA)"),
        ("PHY_MAC", mm10["struct_nonfifo_ljf_edge_jitter"], "High", "Q_Shield_CoTrained", "Greedy_Rule_WasteMin", "Co-Trained vs. Greedy+WM (Adv. LJF High)"),
        ("PHY_MAC", mm10["struct_nonfifo_ljf_edge_jitter"], "High", "Q_Shield_CoTrained", "ZeroRetrain_On_NominalFixed", "Co-Trained vs. Zero-Retr. Nom. (Adv. LJF High)"),
    ):
        row = {"domain": dom_name, "scenario": scen, "pair": desc, "a": pa, "b": pb}
        for met, sc, key in (("ue_energy_per_completed_task_j", 1.0, "E_comp"), ("deadline_violation_fraction", 100.0, "V_viol_pp")):
            row[key] = paired_stats_from_seeds(src[scen][pa][met]["seed_means"], src[scen][pb][met]["seed_means"], scale=sc)
        critic_rows.append(row)

    for dom in ("Static", "Dynamic", "PHY_MAC"):
        sub = [r for r in critic_rows if r["domain"] == dom]
        ae = holm_adjust([r["E_comp"]["exact_signflip_p"] for r in sub])
        av = holm_adjust([r["V_viol_pp"]["exact_signflip_p"] for r in sub])
        for r, pe, pv in zip(sub, ae, av):
            r["E_comp"]["holm_subfamily_sf_p"] = pe
            r["V_viol_pp"]["holm_subfamily_sf_p"] = pv
            r["subfamily_m"] = len(sub)

    # ------------------------------------------------------------------
    # 5. Fresh n=10 Power, Scale (m=6 Holm incl Greedy+WM), PHY Med
    # ------------------------------------------------------------------
    pwr10 = aux10["power_summary"]
    lowtx_paired = {}
    for prof in ("LowTX_EdgeFriendly", "HighTX_PowerAmp"):
        lowtx_paired[prof] = {}
        for cmp_pol in ("Binary_SafeRL", "Greedy_Rule", "Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed", "Stress_QECO_Aligned"):
            lowtx_paired[prof][f"vs_{cmp_pol}"] = {
                "E_comp": paired_stats_from_seeds(pwr10[prof]["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["seed_means"], pwr10[prof][cmp_pol]["ue_energy_per_completed_task_j"]["seed_means"], 1.0),
                "V_viol_pp": paired_stats_from_seeds(pwr10[prof]["Q_Shield_CoTrained"]["deadline_violation_fraction"]["seed_means"], pwr10[prof][cmp_pol]["deadline_violation_fraction"]["seed_means"], 100.0),
            }

    sc10 = aux10["scale_workload_summary"]
    scale_paired = {}
    sc_comps = ("Greedy_Rule", "Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed", "Lyapunov_DPP", "Stress_QECO_Aligned", "Binary_SafeRL")
    for grp in sc10:
        scale_paired[grp] = {}
        for cfg in sc10[grp]:
            md = sc10[grp][cfg]["Medium"]
            blk = {}
            for cp in sc_comps:
                blk[cp] = {
                    "E_comp": paired_stats_from_seeds(md["Q_Shield_CoTrained"]["ue_energy_per_completed_task_j"]["seed_means"], md[cp]["ue_energy_per_completed_task_j"]["seed_means"], 1.0),
                    "V_viol_pp": paired_stats_from_seeds(md["Q_Shield_CoTrained"]["deadline_violation_fraction"]["seed_means"], md[cp]["deadline_violation_fraction"]["seed_means"], 100.0),
                }
            he = holm_adjust([blk[cp]["E_comp"]["exact_signflip_p"] for cp in sc_comps])
            hv = holm_adjust([blk[cp]["V_viol_pp"]["exact_signflip_p"] for cp in sc_comps])
            for cp, pe, pv in zip(sc_comps, he, hv):
                blk[cp]["E_comp"]["holm_6_sf_p"] = pe
                blk[cp]["V_viol_pp"]["holm_6_sf_p"] = pv
            scale_paired[grp][cfg] = blk

    phy_med_paired = {
        "vs_Binary_SafeRL": {
            "E_comp": paired_stats_from_seeds(phy10["PHY_Medium"]["Q_Shield_CoTrained_EWMA"]["ue_energy_per_completed_task_j"]["seed_means"], phy10["PHY_Medium"]["Binary_SafeRL_EWMA"]["ue_energy_per_completed_task_j"]["seed_means"], 1.0),
            "V_viol_pp": paired_stats_from_seeds(phy10["PHY_Medium"]["Q_Shield_CoTrained_EWMA"]["deadline_violation_fraction"]["seed_means"], phy10["PHY_Medium"]["Binary_SafeRL_EWMA"]["deadline_violation_fraction"]["seed_means"], 100.0),
        },
        "vs_Greedy_WasteMin": {
            "E_comp": paired_stats_from_seeds(phy10["PHY_Medium"]["Q_Shield_CoTrained_EWMA"]["ue_energy_per_completed_task_j"]["seed_means"], phy10["PHY_Medium"]["Greedy_WasteMin_EWMA"]["ue_energy_per_completed_task_j"]["seed_means"], 1.0),
            "V_viol_pp": paired_stats_from_seeds(phy10["PHY_Medium"]["Q_Shield_CoTrained_EWMA"]["deadline_violation_fraction"]["seed_means"], phy10["PHY_Medium"]["Greedy_WasteMin_EWMA"]["deadline_violation_fraction"]["seed_means"], 100.0),
        },
    }

    out = {
        "confirmatory_family_m24_n25": conf_rows,
        "f1_global_352_holm_audit_n25": f1_audit_352,
        "exploratory_static_n25": exp_static,
        "matched_pareto_paired_n25": pareto_paired,
        "learned_critic_vs_greedy": critic_rows,
        "lowtx_hightx_paired_fresh10": lowtx_paired,
        "scale_paired_fresh10": scale_paired,
        "phy_med_paired_fresh10": phy_med_paired,
    }
    (EV6 / "recomputed_stats_v6.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    _write_tables_v6(st25, par25, aux10, out)

    print("=== V6 STATS RECOMPUTATION COMPLETE ===")
    print(f"m=24 Confirmatory (n=25): {n_sig_24_sf}/24 sig, {n_qshield_fav}/24 Q-Shield favor, {n_comp_fav}/24 Comparator favor")
    print(f"352-Contrast F1: {f1_audit_352['signflip_holm352_rejections_alpha05']}/352 sign-flip, {f1_audit_352['parametric_t_holm352_rejections_alpha05']}/352 param-t")


def _write_tables_v6(st25, par25, aux10, out) -> None:
    # --- TABLE III: Fresh n=25 Static Benchmark separating both Zero-Retrain backbones ---
    t3_pols = [
        ("Original_QECO", "Original QECO (Legacy)"),
        ("Nominal_QECO_Fixed", r"\textbf{Nominal-QECO-Fixed}"),
        ("Always_Local", r"Always-Local ($360.65$\,J)"),
        ("EDF_Crossover", "EDF-Crossover (Classical)"),
        ("EDF_Crossover_WasteMin", "EDF-Crossover + Waste-Min (Or.)"),
        ("Greedy_Rule", "Greedy-Rule (Oracle)"),
        ("Greedy_Rule_WasteMin", r"\textbf{Greedy-Rule + Waste-Min (Or.)}"),
        ("Stress_QECO_Aligned", "Stress-QECO-Aligned"),
        ("CMDP_DRL", "CMDP-DRL (Adapted)"),
        ("Lyapunov_DPP", "Lyapunov-DPP (Adapted)"),
        ("Binary_SafeRL", "Binary-SafeRL (Adapted)"),
        ("Q_Shield_NoQ_Aligned", "Q-Shield (No-Q Aligned)"),
        ("Q_Shield_ZeroRetrain", "Zero-Retrain (Orig.\\ LSTM)"),
        ("ZeroRetrain_On_NominalFixed", r"\textbf{Zero-Retrain (Nom.-Fixed)}"),
        ("Q_Shield_CoTrained", r"\textbf{Q-Shield (Co-Trained)}"),
    ]
    t3 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fresh Held-Out Static Benchmark ($n=25$ Disjoint Seeds $\times$ $20$ Episodes): $\bar{E}_{\mathrm{comp}}$ (J/task), $\bar{E}_{\mathrm{arr}}$ (J/task), and Violations $V_{\mathrm{viol}}$ (\%)}",
        r"\label{tab:static_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l ccc ccc ccc ccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Policy}} & \multicolumn{3}{c}{\textbf{Normal ($C=14.0$)}} & \multicolumn{3}{c}{\textbf{Medium ($C=8.49$)}} & \multicolumn{3}{c}{\textbf{High ($C=6.33$)}} & \multicolumn{3}{c}{\textbf{Extreme-OOD ($C=4.50$)}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
        r" & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ \\",
        r"\midrule",
    ]
    best_e = {st: min(st25["summary"][st][pk]["ue_energy_per_completed_task_j"]["mean"] for pk, _ in t3_pols if pk in st25["summary"][st]) for st in ("Normal", "Medium", "High", "Extreme_OOD")}
    best_v = {st: min(st25["summary"][st][pk]["deadline_violation_fraction"]["mean"] for pk, _ in t3_pols if pk in st25["summary"][st] and pk != "Always_Local") for st in ("Normal", "Medium", "High", "Extreme_OOD")}
    for pk, plbl in t3_pols:
        if pk in ("Stress_QECO_Aligned", "CMDP_DRL", "Q_Shield_NoQ_Aligned"):
            t3.append(r"\midrule")
        cells = [plbl]
        for st in ("Normal", "Medium", "High", "Extreme_OOD"):
            d = st25["summary"][st][pk]
            is_be = abs(d["ue_energy_per_completed_task_j"]["mean"] - best_e[st]) < 1e-12
            is_bv = abs(d["deadline_violation_fraction"]["mean"] - best_v[st]) < 1e-12
            ec_s = _fmt_msd_b(d["ue_energy_per_completed_task_j"], 1.0, 4) if is_be else _fmt_msd(d["ue_energy_per_completed_task_j"], 1.0, 4)
            ea_s = f"${d['ue_energy_per_arrived_task_j']['mean']:.3f}$"
            vv_s = _fmt_msd_b(d["deadline_violation_fraction"], 100.0, 2) if is_bv else _fmt_msd(d["deadline_violation_fraction"], 100.0, 2)
            cells.extend([ec_s, ea_s, vv_s])
        t3.append(" & ".join(cells) + r" \\")
    t3.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\textwidth}{\scriptsize Note: \texttt{Zero-Retrain (Nom.-Fixed)} wraps the primary nominal baseline \texttt{Nominal-QECO-Fixed} ($0.7015$--$1.1824$\,J/task), whereas \texttt{Zero-Retrain (Orig.\ LSTM)} wraps legacy \texttt{Original QECO} LSTMs ($0.6931$--$1.1815$\,J/task). Metric note: $\bar{E}_{\mathrm{arr}} = \bar{E}_{\mathrm{comp}}(1-V_{\mathrm{viol}})$ drops on high-failure policies (\texttt{Always-Local} reaches $0.602$\,J/arr.\ by failing $52.56\%$ of tasks). Complete static EWMA rows (all differing by $<0.003$\,J/task and $<0.03$\,pp) appear in the Supplement.}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table3_v6.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # --- TABLE IV: Clean Ablation & Backbone-Agnostic Layers ---
    def _dcell(st: str, pa: str, pb: str, dec_e: int = 4) -> str:
        e = paired_stats_from_seeds(st25["summary"][st][pa]["ue_energy_per_completed_task_j"]["seed_means"], st25["summary"][st][pb]["ue_energy_per_completed_task_j"]["seed_means"], 1.0)
        v = paired_stats_from_seeds(st25["summary"][st][pa]["deadline_violation_fraction"]["seed_means"], st25["summary"][st][pb]["deadline_violation_fraction"]["seed_means"], 100.0)
        se = "*" if e["exact_signflip_p"] <= 0.001 else ""
        sv = "*" if v["exact_signflip_p"] <= 0.001 else ""
        return f"${_fmt_signed(e['mean_diff'], dec_e)}{se}$ & ${_fmt_signed(v['mean_diff'], 2)}{sv}$"

    t4 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Clean Ablation on Bug-Free Backbones \& Backbone-Agnostic Fallback ($n=25$ Fresh Seeds)}",
        r"\label{tab:decomp}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.3pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l cc cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Mechanism / Backbone Contrast}} & \multicolumn{2}{c}{\textbf{Medium ($C=8.49$)}} & \multicolumn{2}{c}{\textbf{High ($C=6.33$)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & $\Delta\bar{E}_{\mathrm{comp}}$ (J/task) & $\Delta V$ (pp) & $\Delta\bar{E}_{\mathrm{comp}}$ (J/task) & $\Delta V$ (pp) \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{\textbf{Part A: Three-Stage Reference Decomposition}}} \\",
        f"Bug+Arch Fix (Nom.-Fixed $-$ Orig.) & {_dcell('Medium', 'Nominal_QECO_Fixed', 'Original_QECO')} & {_dcell('High', 'Nominal_QECO_Fixed', 'Original_QECO')} \\\\",
        f"Stress Curric.\\ (Stress-Al.\\ $-$ Nom.-Fixed) & {_dcell('Medium', 'Stress_QECO_Aligned', 'Nominal_QECO_Fixed')} & {_dcell('High', 'Stress_QECO_Aligned', 'Nominal_QECO_Fixed')} \\\\",
        f"Q-Shield Total (Co-Tr.\\ $-$ Stress-Al.) & {_dcell('Medium', 'Q_Shield_CoTrained', 'Stress_QECO_Aligned')} & {_dcell('High', 'Q_Shield_CoTrained', 'Stress_QECO_Aligned')} \\\\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{\textbf{Part B: Clean Ladder Built on Bug-Free Stress-Aligned}}} \\",
        f"S1$-$S0: Feas.\\ Screen ($+$Feas $-$ Stress-Al.) & {_dcell('Medium', 'Abl_Feas_Only', 'Stress_QECO_Aligned')} & {_dcell('High', 'Abl_Feas_Only', 'Stress_QECO_Aligned')} \\\\",
        f"S2$-$S1: Waste-Min Fallback ($+$Fallb.\\ $-$ Feas) & {_dcell('Medium', 'Abl_Waste_Fallback', 'Abl_Feas_Only')} & {_dcell('High', 'Abl_Waste_Fallback', 'Abl_Feas_Only')} \\\\",
        f"S4$-$S3: Co-Trained $Q$ (Co-Tr.\\ $-$ No-Q Al.) & {_dcell('Medium', 'Q_Shield_CoTrained', 'Q_Shield_NoQ_Aligned')} & {_dcell('High', 'Q_Shield_CoTrained', 'Q_Shield_NoQ_Aligned')} \\\\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{\textbf{Part C: Backbone-Agnostic Feasibility/Fallback Layers}}} \\",
        f"EDF-Cross.\\ $+$ Screen/Fallb.\\ ($+$WM $-$ EDF) & {_dcell('Medium', 'EDF_Crossover_WasteMin', 'EDF_Crossover')} & {_dcell('High', 'EDF_Crossover_WasteMin', 'EDF_Crossover')} \\\\",
        f"Greedy-Rule $+$ Fallback Only ($+$WM $-$ Greedy) & {_dcell('Medium', 'Greedy_Rule_WasteMin', 'Greedy_Rule')} & {_dcell('High', 'Greedy_Rule_WasteMin', 'Greedy_Rule')} \\\\",
        f"Zero-Retr.\\ on Nom.-Fixed ($+$QS $-$ Nom.-Fix.) & {_dcell('Medium', 'ZeroRetrain_On_NominalFixed', 'Nominal_QECO_Fixed')} & {_dcell('High', 'ZeroRetrain_On_NominalFixed', 'Nominal_QECO_Fixed')} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\columnwidth}{\scriptsize $^*$Exact $2^{25}$ sign-flip $p_{\mathrm{sf}}<0.001$ ($n=25$ fresh seeds). Stage~2 screening (\texttt{S1}) delivers the bulk of congestion savings, waste-min fallback tunes energy vs.\ violations, Co-Trained $Q$ cuts High violations ($-2.18$\,pp), and wrapping \texttt{Nominal-QECO-Fixed} saves $-9.6\%$ ($-0.1009$\,J/task) and $-3.66$\,pp at Medium without retraining.}",
        r"\end{table}",
    ]
    (ROOT / "generated_table4_v6.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # --- TABLE V: n=25 Confirmatory (m_conf=24 locked) & Exploratory F1 ---
    conf_idx = {(r["tier"], r["comparator"], r["metric"]): r for r in out["confirmatory_family_m24_n25"]}
    comp_tex = {
        "Nominal_QECO_Fixed": r"\textbf{Nominal-QECO-Fixed}",
        "Stress_QECO_Aligned": "Stress-QECO-Aligned",
        "Greedy_Rule": "Greedy-Rule (Oracle)",
        "Greedy_Rule_WasteMin": r"\textbf{Greedy + Waste-Min (Or.)}",
        "Binary_SafeRL": "Binary-SafeRL (Adapted)",
        "Q_Shield_NoQ_Aligned": "Q-Shield (No-Q Aligned)",
        "EDF_Crossover": "EDF-Crossover (Classical)",
        "CMDP_DRL": "CMDP-DRL (Adapted)",
        "Lyapunov_DPP": "Lyapunov-DPP (Adapted)",
        "ZeroRetrain_On_NominalFixed": r"Zero-Retrain (Nom.-Fixed)",
        "Q_Shield_ZeroRetrain": "Zero-Retrain (Orig.\\ LSTM)",
        "Always_Local": r"Always-Local ($0.602$\,J/arr.)",
    }
    t5 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fresh Held-Out Paired Inference for Co-Trained Q-Shield ($n=25$ Workload Seeds Across $10$ Checkpoints): Primary Confirmatory ($m_{\mathrm{conf}}=24$) \& $352$-Contrast $F1$ Audit}",
        r"\label{tab:paired_f1}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c c c}",
        r"\toprule",
        r"\textbf{Tier} & \textbf{Comparison (Co-Trained vs.\ Baseline)} & $\Delta\bar{E}_{\mathrm{comp}}$ [95\% CI] (J/task) & $d_z$ & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{H,24,sf}}$ & $\Delta V_{\mathrm{viol}}$ [95\% CI] (pp) & $d_z$ & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{H,24,sf}}$ \\",
        r"\midrule",
        rf"\multicolumn{{10}}{{l}}{{\textit{{\textbf{{Part A: Locked Confirmatory Family ($m_{{\mathrm{{conf}}}}=24$; exact $2^{{25}}$ sign-flip Holm; {out['f1_global_352_holm_audit_n25']['confirmatory_m24_sig']}/24 sig., {out['f1_global_352_holm_audit_n25']['confirmatory_m24_qshield_favor']}/24 Q-Shield favor, {out['f1_global_352_holm_audit_n25']['confirmatory_m24_comparator_favor']}/24 Comparator favor)}}}}}} \\",
    ]
    for tier in ("Medium", "High"):
        for pk in ("Nominal_QECO_Fixed", "Stress_QECO_Aligned", "Greedy_Rule", "Greedy_Rule_WasteMin", "Binary_SafeRL", "Q_Shield_NoQ_Aligned"):
            re = conf_idx[(tier, pk, "E_comp")]
            rv = conf_idx[(tier, pk, "V_viol_pp")]
            de_s = f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)}"
            dv_s = f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)}"
            note_e = r"$^{\dagger}$" if re["mean_diff"] > 0 else ""
            note_v = r"$^{\dagger}$" if rv["mean_diff"] > 0 else ""
            t5.append(
                f"{tier} & vs.\\ {comp_tex[pk]} & {de_s}{note_e} & ${_fmt_signed(re['cohens_dz'], 2)}$ & {_fmt_p_sci(re['exact_signflip_p'])} & {_fmt_p_holm(re['holm_confirmatory_m24_sf_p'])} & "
                f"{dv_s}{note_v} & ${_fmt_signed(rv['cohens_dz'], 2)}$ & {_fmt_p_sci(rv['exact_signflip_p'])} & {_fmt_p_holm(rv['holm_confirmatory_m24_sf_p'])} \\\\"
            )
    t5.append(r"\midrule")
    t5.append(r"\multicolumn{10}{l}{\textit{\textbf{Part B: Full-$F1$ Global Holm-Audited Exploratory Contrasts ($m_{F1}=352$ across $4$ tiers $\times$ $4$ metrics $\times$ $22$ contrasts; $n=25$ workload seeds)}}} \\")
    for row in out["exploratory_static_n25"]:
        re, rv = row["E_comp"], row["V_viol_pp"]
        tstr = "Ext.-OOD" if row["tier"] == "Extreme_OOD" else row["tier"]
        de_s = f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)}"
        dv_s = f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)}"
        he = _fmt_p_holm(re["holm352_sf_p"]) if "holm352_sf_p" in re else _fmt_p_sci(re["exact_signflip_p"])
        hv = _fmt_p_holm(rv["holm352_sf_p"]) if "holm352_sf_p" in rv else _fmt_p_sci(rv["exact_signflip_p"])
        t5.append(
            f"{tstr} & vs.\\ {comp_tex[row['pb']]} & {de_s} & ${_fmt_signed(re['cohens_dz'], 2)}$ & {_fmt_p_sci(re['exact_signflip_p'])} & {he} & "
            f"{dv_s} & ${_fmt_signed(rv['cohens_dz'], 2)}$ & {_fmt_p_sci(rv['exact_signflip_p'])} & {hv} \\\\"
        )
    f1a = out["f1_global_352_holm_audit_n25"]
    t5.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        rf"\parbox{{\textwidth}}{{\scriptsize Part~A tests paired workload variability across the $10$-checkpoint ensemble ($2^{{25}}$ sign-flip Holm; $^\dagger$ marks the $5/24$ contrasts favoring comparators: \texttt{{Greedy+Waste-Min}} and \texttt{{No-Q Aligned}} save energy at Med/High, \texttt{{Binary-SafeRL}} saves High violations). Part~B shows $p_{{\mathrm{{H,352,sf}}}}$ where present ({f1a['signflip_holm352_rejections_alpha05']}/352 exact rejections) or raw $p_{{\mathrm{{sf}}}}$ for post-lock additions.}}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table5_v6.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")

    # --- TABLE VI (Pareto) ---
    t11 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Full $p_{\mathrm{ret}}$ Energy--Violation Pareto Sweep \& Matched-Backbone \texttt{Binary-SafeRL} Comparison ($n=25$ Fresh Seeds)}",
        r"\label{tab:pareto_sweep}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l cccc cccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Policy / Backbone / Infeasible Rule}} & \multicolumn{4}{c}{\textbf{High Stress ($C=6.33$)}} & \multicolumn{4}{c}{\textbf{Extreme-OOD ($C=4.50$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r" & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ (\%) & $W_{\mathrm{waste}}$ (\%) & $\bar{E}_{\mathrm{comp}}$ & $\bar{E}_{\mathrm{arr}}$ & $V_{\mathrm{viol}}$ (\%) & $W_{\mathrm{waste}}$ (\%) \\",
        r"\midrule",
    ]
    rows11 = [
        ("CoTr_QShield", "0.00", r"\textbf{Q-Shield Co-Trained ($p_{\mathrm{ret}}=0.00$, Default)}"),
        ("CoTr_QShield", "0.25", r"Q-Shield Co-Trained ($p_{\mathrm{ret}}=0.25$)"),
        ("CoTr_QShield", "0.50", r"\textbf{Q-Shield Co-Trained ($p_{\mathrm{ret}}=0.50$, High-Matched)}"),
        ("CoTr_QShield", "0.65", r"\textbf{Q-Shield Co-Trained ($p_{\mathrm{ret}}=0.65$, OOD-Matched)}"),
        ("CoTr_QShield", "0.75", r"Q-Shield Co-Trained ($p_{\mathrm{ret}}=0.75$)"),
        ("CoTr_QShield", "1.00", r"Q-Shield Co-Trained ($p_{\mathrm{ret}}=1.00$, Full Retention)"),
        ("CoTr_BinarySafeRL", "1.00", r"Binary-SafeRL (Co-Trained Backbone, $\max Q$)"),
        None,
        ("StressAl_QShield", "0.00", r"Q-Shield + Stress-Aligned ($p_{\mathrm{ret}}=0.00$)"),
        ("StressAl_QShield", "0.65", r"Q-Shield + Stress-Aligned ($p_{\mathrm{ret}}=0.65$)"),
        ("StressAl_QShield", "1.00", r"Q-Shield + Stress-Aligned ($p_{\mathrm{ret}}=1.00$)"),
        ("StressAl_BinarySafeRL", "1.00", r"Binary-SafeRL (Stress-Aligned Backbone, $\max Q$)"),
    ]
    for item in rows11:
        if item is None:
            t11.append(r"\midrule")
            continue
        var, pv, lbl = item
        cells = [lbl]
        for st in ("High", "Extreme_OOD"):
            d = par25["summary"][st][var][pv]
            cells.extend([
                _fmt_msd(d["ue_energy_per_completed_task_j"], 1.0, 4),
                f"${d['ue_energy_per_arrived_task_j']['mean']:.3f}$",
                _fmt_msd(d["deadline_violation_fraction"], 100.0, 2),
                f"${d['wasted_ue_energy_fraction']['mean']*100:.2f}$",
            ])
        t11.append(" & ".join(cells) + r" \\")
    ph = out["matched_pareto_paired_n25"]["High"]["CoTr_Matched_vs_StressAl_BinarySafeRL"]
    po = out["matched_pareto_paired_n25"]["Extreme_OOD"]["CoTr_Matched_vs_StressAl_BinarySafeRL"]
    t11.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        rf"\parbox{{\textwidth}}{{\scriptsize Matched-violation audit ($n=25$): against \texttt{{Binary-SafeRL (Stress-Aligned)}}, Co-Trained Q-Shield expends less energy at matched violations in both High ($p_{{\mathrm{{ret}}}}=0.50$: $19.97\%$ vs.\ $19.96\%$, $\Delta\bar{{E}}_{{\mathrm{{comp}}}}={_fmt_signed(ph['E_comp']['mean_diff'],4)}$, $\Delta\bar{{E}}_{{\mathrm{{arr}}}}={_fmt_signed(ph['E_arr']['mean_diff'],4)}$, $p_{{\mathrm{{sf}}}}=6.0\times 10^{{-8}}$) and Extreme-OOD ($p_{{\mathrm{{ret}}}}=0.65$: $30.41\%$ vs.\ $30.61\%$, $\Delta\bar{{E}}_{{\mathrm{{comp}}}}={_fmt_signed(po['E_comp']['mean_diff'],4)}$, $\Delta\bar{{E}}_{{\mathrm{{arr}}}}={_fmt_signed(po['E_arr']['mean_diff'],4)}$). On an identical Co-Trained backbone, \texttt{{Binary-SafeRL}} reaches $18.76\%$/$25.13\%$ at $+0.0195$/$+0.0291$\,J/task higher energy.}}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table11_v6.tex").write_text("\n".join(t11) + "\n", encoding="utf-8")

    # --- TABLE VII: Non-Redundant Learned Critic Isolation (Static n=25 + Fresh Dyn/PHY/LJF n=10) ---
    cmap = {(r["domain"], r["scenario"], r["a"], r["b"]): r for r in out["learned_critic_vs_greedy"]}
    t6 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Non-Redundant Isolation of Learned Critic Value vs.\ Screening, \texttt{Greedy+Waste-Min}, and \texttt{Zero-Retrain (Nom.-Fixed)} (Static $n=25$; Dyn/PHY/LJF $n=10$)}",
        r"\label{tab:critic_vs_greedy}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.0pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c}",
        r"\toprule",
        r"\textbf{Paired Contrast} & \textbf{Condition} & $\Delta\bar{E}_{\mathrm{comp}}$ [95\% CI] (J/task) & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{Holm,sub}}$ & $\Delta V_{\mathrm{viol}}$ [95\% CI] (pp) & Raw $p_{\mathrm{sf}}$ & $p_{\mathrm{Holm,sub}}$ \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{\textbf{Static Stress Sub-Family ($n=25$ fresh seeds; $m_{\mathrm{stat}}=16$ contrasts per metric; non-redundant with Table~\ref{tab:paired_f1})}}} \\",
    ]
    scen_lbl = {
        "Normal": r"Static Normal ($14.0$)", "Medium": r"Static Medium ($8.49$)", "High": r"Static High ($6.33$)", "Extreme_OOD": r"Static Ext.-OOD ($4.50$)",
        "a_day1_validation_burst": r"Dyn.\ \texttt{a\_day1} ($n=10$)", "R1_StepDrop": r"Dyn.\ \texttt{R1} ($n=10$)", "R3_AdversarialOsc": r"Dyn.\ \texttt{R3} ($n=10$)",
        "PHY_Medium": r"PHY Med $-80$\,dBm ($n=10$)", "PHY_High": r"PHY High $-73$\,dBm ($n=10$)", "PHY_Dynamic_Burst": r"PHY Burst ($n=10$)",
    }
    st_keys = [
        ("Static", "Normal", "ZeroRetrain_On_NominalFixed", "Greedy_Rule"),
        ("Static", "Medium", "ZeroRetrain_On_NominalFixed", "Greedy_Rule"),
        ("Static", "High", "ZeroRetrain_On_NominalFixed", "Greedy_Rule"),
        ("Static", "Extreme_OOD", "ZeroRetrain_On_NominalFixed", "Greedy_Rule"),
        ("Static", "Medium", "ZeroRetrain_On_NominalFixed", "Greedy_Rule_WasteMin"),
        ("Static", "High", "ZeroRetrain_On_NominalFixed", "Greedy_Rule_WasteMin"),
        ("Static", "Medium", "ZeroRetrain_On_NominalFixed", "Q_Shield_NoQ_Aligned"),
        ("Static", "High", "ZeroRetrain_On_NominalFixed", "Q_Shield_NoQ_Aligned"),
        None,
        ("Static", "Normal", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_WasteMin_EWMA"),
        ("Static", "Medium", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_WasteMin_EWMA"),
        ("Static", "High", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_WasteMin_EWMA"),
        ("Static", "Extreme_OOD", "Q_Shield_CoTrained_EWMA", "Greedy_Rule_WasteMin_EWMA"),
        ("Static", "Normal", "Q_Shield_CoTrained", "ZeroRetrain_On_NominalFixed"),
        ("Static", "Medium", "Q_Shield_CoTrained", "ZeroRetrain_On_NominalFixed"),
        ("Static", "High", "Q_Shield_CoTrained", "ZeroRetrain_On_NominalFixed"),
        ("Static", "Extreme_OOD", "Q_Shield_CoTrained", "ZeroRetrain_On_NominalFixed"),
    ]
    for item in st_keys:
        if item is None:
            t6.append(r"\midrule")
            continue
        r = cmap[item]
        re, rv = r["E_comp"], r["V_viol_pp"]
        t6.append(
            f"{r['pair']} & {scen_lbl[item[1]]} & "
            f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)} & {_fmt_p_sci(re['exact_signflip_p'])} & {_fmt_p_holm(re['holm_subfamily_sf_p'])} & "
            f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)} & {_fmt_p_sci(rv['exact_signflip_p'])} & {_fmt_p_holm(rv['holm_subfamily_sf_p'])} \\\\"
        )
    t6.append(r"\midrule")
    t6.append(r"\multicolumn{8}{l}{\textit{\textbf{Dynamic Bursts ($n=10$, $m_{\mathrm{dyn}}=5$, $^{\mathrm{d}}$) \& $5.2$\,GHz PHY/MAC + Adversarial LJF ($n=10$, $m_{\mathrm{adv}}=5$, $^{\mathrm{p}}$)}}} \\")
    for dom, sc, pa, pb, lbl_ov, tag in (
        ("Dynamic", "a_day1_validation_burst", "ZeroRetrain_NomFixed_EWMA", "Greedy_WasteMin_EWMA", r"Dyn.\ \texttt{a\_day1} ($n=10$)", "d"),
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", r"Dyn.\ \texttt{a\_day1} ($n=10$)", "d"),
        ("Dynamic", "R1_StepDrop", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", r"Dyn.\ \texttt{R1} ($n=10$)", "d"),
        ("Dynamic", "R3_AdversarialOsc", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", r"Dyn.\ \texttt{R3} ($n=10$)", "d"),
        ("Dynamic", "a_day1_validation_burst", "Q_Shield_CoTrained_EWMA", "ZeroRetrain_NomFixed_EWMA", r"Dyn.\ \texttt{a\_day1} ($n=10$)", "d"),
        ("PHY_MAC", "PHY_Medium", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", r"PHY Med $-80$\,dBm ($n=10$)", "p"),
        ("PHY_MAC", "PHY_High", "Q_Shield_CoTrained_EWMA", "Greedy_WasteMin_EWMA", r"PHY High $-73$\,dBm ($n=10$)", "p"),
        ("PHY_MAC", "PHY_Dynamic_Burst", "Q_Shield_CoTrained_EWMA", "ZeroRetrain_NomFixed_EWMA", r"PHY Burst ($n=10$)", "p"),
        ("PHY_MAC", "High", "Q_Shield_CoTrained", "Greedy_Rule_WasteMin", r"Adv.\ LJF High ($n=10$)", "p"),
        ("PHY_MAC", "High", "Q_Shield_CoTrained", "ZeroRetrain_On_NominalFixed", r"Adv.\ LJF High ($n=10$)", "p"),
    ):
        r = cmap[(dom, sc, pa, pb)]
        re, rv = r["E_comp"], r["V_viol_pp"]
        t6.append(
            f"{r['pair']} & {lbl_ov} & "
            f"${_fmt_signed(re['mean_diff'], 4)}$ {_fmt_ci(re['ci95'], 4)} & {_fmt_p_sci(re['exact_signflip_p'])} & {_fmt_p_holm(re['holm_subfamily_sf_p'])}$^{{\\mathrm{{{tag}}}}}$ & "
            f"${_fmt_signed(rv['mean_diff'], 2)}$ {_fmt_ci(rv['ci95'], 2)} & {_fmt_p_sci(rv['exact_signflip_p'])} & {_fmt_p_holm(rv['holm_subfamily_sf_p'])}$^{{\\mathrm{{{tag}}}}}$ \\\\"
        )
    t6.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\textwidth}{\scriptsize Static rows use exact $2^{25}$ sign-flip Holm ($m_{\mathrm{stat}}=16$); Dynamic ($^{\mathrm{d}}m_{\mathrm{dyn}}=5$) and PHY/Adversarial LJF ($^{\mathrm{p}}m_{\mathrm{adv}}=5$) use $n=10$ exact sign-flip Holm. Note how under dynamic bursts and adversarial LJF queue inversion, Co-Trained $Q$-guidance outperforms both \texttt{Greedy+Waste-Min} and \texttt{Zero-Retrain (Nom.-Fixed)} on both energy and violations.}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table6_v6.tex").write_text("\n".join(t6) + "\n", encoding="utf-8")

    # --- TABLE VIII: Fresh n=10 Parametric, Structural (SJF & Adversarial LJF) & Stale Telemetry ---
    mm10 = aux10["mismatch_summary"]
    t7 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Parametric, Structural (Density, SJF, Adversarial LJF), \& Stale Telemetry Mismatch ($n=10$ Fresh Seeds)}",
        r"\label{tab:ablation_mismatch}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l cc cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Mismatch Condition (Policy)}} & \multicolumn{2}{c}{\textbf{Medium ($C=8.49$)}} & \multicolumn{2}{c}{\textbf{High ($C=6.33$)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) \\",
        r"\midrule",
    ]
    for md, pol, lbl in (
        ("param_nominal", "Q_Shield_CoTrained", r"Nominal Ref.\ (Co-Tr.)"),
        ("param_edge_cap_0.5x", "Q_Shield_CoTrained", r"Param: $\hat{C}_e=0.5\times$ (Co-Tr.)"),
        ("param_conc_plus4", "Q_Shield_CoTrained", r"Param: $\Delta m_e=+4$ (Co-Tr.)"),
    ):
        m_d, h_d = mm10[md]["Medium"][pol], mm10[md]["High"][pol]
        t7.append(rf"{lbl} & {_fmt_msd(m_d['ue_energy_per_completed_task_j'])} & {_fmt_msd(m_d['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(h_d['ue_energy_per_completed_task_j'])} & {_fmt_msd(h_d['deadline_violation_fraction'], 100.0, 2)} \\")
    for pol, ptag in (
        ("Greedy_Rule_WasteMin", "Greedy+WM"),
        ("ZeroRetrain_On_NominalFixed", "ZR-Nom."),
        ("Q_Shield_ZeroRetrain", "ZR-Orig."),
        ("Binary_SafeRL", "Binary-SafeRL"),
        ("Q_Shield_CoTrained", "Co-Tr."),
    ):
        m_d, h_d = mm10["stale_3slots_audit"]["Medium"][pol], mm10["stale_3slots_audit"]["High"][pol]
        t7.append(rf"Stale $3$-slot ({ptag}) & {_fmt_msd(m_d['ue_energy_per_completed_task_j'])} & {_fmt_msd(m_d['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(h_d['ue_energy_per_completed_task_j'])} & {_fmt_msd(h_d['deadline_violation_fraction'], 100.0, 2)} \\")
    t7.append(r"\midrule")
    for md, mlbl, pols in (
        ("struct_density_jitter_30", r"$\pm 30\%$ Dens.\ Jit.", ("Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed", "Binary_SafeRL", "Q_Shield_CoTrained")),
        ("struct_nonfifo_sjf_edge_jitter", r"Non-FIFO SJF+Jit.", ("Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed", "Q_Shield_ZeroRetrain", "Q_Shield_CoTrained")),
        ("struct_nonfifo_ljf_edge_jitter", r"\textbf{Adv.\ Non-FIFO LJF}", ("Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed", "Q_Shield_ZeroRetrain", "Binary_SafeRL", "Q_Shield_CoTrained")),
    ):
        ptag_map = {
            "Greedy_Rule_WasteMin": "Greedy+WM",
            "ZeroRetrain_On_NominalFixed": "ZR-Nom.",
            "Q_Shield_ZeroRetrain": "ZR-Orig.",
            "Binary_SafeRL": "Binary-SafeRL",
            "Q_Shield_CoTrained": r"\textbf{Co-Tr.}",
        }
        for pol in pols:
            m_d, h_d = mm10[md]["Medium"][pol], mm10[md]["High"][pol]
            t7.append(rf"{mlbl} ({ptag_map[pol]}) & {_fmt_msd(m_d['ue_energy_per_completed_task_j'])} & {_fmt_msd(m_d['deadline_violation_fraction'], 100.0, 2)} & {_fmt_msd(h_d['ue_energy_per_completed_task_j'])} & {_fmt_msd(h_d['deadline_violation_fraction'], 100.0, 2)} \\")
    t7.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (ROOT / "generated_table7_v6.tex").write_text("\n".join(t7) + "\n", encoding="utf-8")

    # --- TABLE IX: Fresh n=10 Dynamic Traces (with Greedy+WM & ZR-NomFix!) ---
    dyn10 = aux10["dynamic_summary"]
    dyn_scs = ["a_day1_validation_burst", "s_day1_validation_burst", "R1_StepDrop", "R3_AdversarialOsc"]
    t8_pols = [
        ("Nominal_QECO_Fixed", r"\textbf{Nominal-QECO-Fixed}"),
        ("EDF_Crossover", "EDF-Crossover (Classical)"),
        ("Greedy_Oracle", "Greedy-Rule (Oracle)"),
        ("Greedy_WasteMin_Oracle", "Greedy + Waste-Min (Oracle)"),
        ("Stress_QECO_Aligned_Oracle", "Stress-Aligned"),
        ("CMDP_DRL_Oracle", "CMDP-DRL (Oracle)"),
        ("Lyapunov_DPP_Oracle", "Lyapunov-DPP (Oracle)"),
        ("Binary_SafeRL_Oracle", "Binary-SafeRL (Oracle)"),
        ("ZeroRetrain_NomFixed_Oracle", "Zero-Retr.\\ Nom.-Fix.\\ (Or.)"),
        ("Q_Shield_ZeroRetrain_Oracle", "Zero-Retr.\\ Orig.\\ LSTM (Or.)"),
        ("Q_Shield_CoTrained_Oracle", r"\textbf{Q-Shield Co-Tr.\ (Or.)}"),
        ("Greedy_WasteMin_EWMA", "Greedy + Waste-Min (EWMA)"),
        ("ZeroRetrain_NomFixed_EWMA", "Zero-Retr.\\ Nom.-Fix.\\ (EWMA)"),
        ("Q_Shield_ZeroRetrain_EWMA", "Zero-Retr.\\ Orig.\\ LSTM (EWMA)"),
        ("Q_Shield_CoTrained_EWMA", r"\textbf{Q-Shield Co-Tr.\ (EWMA)}"),
    ]
    t8 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Dynamic Smart-Factory Traces \& Non-Stationary Stressors ($n=10$ Fresh Seeds, Exploratory): $\bar{E}_{\mathrm{comp}}$ (J/task) and Violations (\%)}",
        r"\label{tab:dynamic}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l cc cc cc cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Policy}} & \multicolumn{2}{c}{\texttt{a\_day1} Burst} & \multicolumn{2}{c}{\texttt{s\_day1} Burst} & \multicolumn{2}{c}{\texttt{R1} Step-Drop} & \multicolumn{2}{c}{\texttt{R3} Adv.\ Osc.} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ (J/task) & Viol (\%) \\",
        r"\midrule",
    ]
    for pk, plbl in t8_pols:
        if pk == "Greedy_WasteMin_EWMA":
            t8.append(r"\midrule")
        cells = [plbl]
        for sc in dyn_scs:
            d = dyn10[sc][pk]
            b_e = min(dyn10[sc][p]["ue_energy_per_completed_task_j"]["mean"] for p, _ in t8_pols)
            b_v = min(dyn10[sc][p]["deadline_violation_fraction"]["mean"] for p, _ in t8_pols)
            ec = _fmt_msd_b(d["ue_energy_per_completed_task_j"], 1.0, 4) if abs(d["ue_energy_per_completed_task_j"]["mean"] - b_e) < 1e-12 else _fmt_msd(d["ue_energy_per_completed_task_j"], 1.0, 4)
            vv = _fmt_msd_b(d["deadline_violation_fraction"], 100.0, 2) if abs(d["deadline_violation_fraction"]["mean"] - b_v) < 1e-12 else _fmt_msd(d["deadline_violation_fraction"], 100.0, 2)
            cells.extend([ec, vv])
        t8.append(" & ".join(cells) + r" \\")
    t8.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (ROOT / "generated_table8_v6.tex").write_text("\n".join(t8) + "\n", encoding="utf-8")

    # --- TABLE X: Fresh n=10 5.2 GHz PHY/MAC (with Greedy+WM & ZR-NomFix!) ---
    phy10 = aux10["phy_mac_summary"]
    ptiers = ["PHY_Normal", "PHY_Medium", "PHY_High", "PHY_Dynamic_Burst"]
    t9_rows = [
        ("Nominal_QECO_Fixed_EWMA", r"\textbf{Nominal-QECO-Fixed (EWMA)}"),
        ("Greedy_Rule_EWMA", "Greedy-Rule (EWMA)"),
        ("Greedy_WasteMin_EWMA", r"\textbf{Greedy + Waste-Min (EWMA)}"),
        ("Stress_QECO_Aligned_EWMA", "Stress-Aligned (EWMA)"),
        ("CMDP_DRL_EWMA", "CMDP-DRL (EWMA)"),
        ("Lyapunov_DPP_EWMA", "Lyapunov-DPP (EWMA)"),
        ("Binary_SafeRL_EWMA", "Binary-SafeRL (EWMA)"),
        ("Q_Shield_NoQ_Aligned_EWMA", "Q-Shield No-Q Al.\\ (EWMA)"),
        ("ZeroRetrain_NomFixed_EWMA", r"\textbf{Zero-Retr.\ Nom.-Fix.\ (EWMA)}"),
        ("Q_Shield_ZeroRetrain_EWMA", "Zero-Retr.\\ Orig.\\ LSTM (EWMA)"),
        ("Q_Shield_CoTrained_EWMA", r"\textbf{Co-Trained (EWMA)}"),
        None,
        ("Q_Shield_CoTrained_OraclePHY", "Co-Trained (Raw CSI Subst.)"),
        ("Q_Shield_NoQ_Aligned_RawCSI", "Q-Shield No-Q Al.\\ (Raw CSI)"),
        ("Greedy_Rule_RawCSI", "Greedy-Rule (Raw CSI)"),
    ]
    t9 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Branch~A2: Stochastic $5.2$\,GHz Wireless PHY/MAC Validation ($n=10$ Fresh Seeds, Mean $\pm$ SD, Exploratory): $\bar{E}_{\mathrm{comp}}$, Violations (\%), and ARQ Drops}",
        r"\label{tab:phy_mac}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l cc cc cc cc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Policy}} & \multicolumn{2}{c}{\textbf{Normal ($-92$\,dBm)}} & \multicolumn{2}{c}{\textbf{Medium ($-80$\,dBm)}} & \multicolumn{2}{c}{\textbf{High ($-73$\,dBm)}} & \multicolumn{2}{c}{\textbf{Dynamic Burst}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & J/task & Viol\% (Drops) & J/task & Viol\% (Drops) & J/task & Viol\% (Drops) & J/task & Viol\% (Drops) \\",
        r"\midrule",
    ]
    ewma_only_keys = [r[0] for r in t9_rows[:11] if r is not None]
    for item in t9_rows:
        if item is None:
            t9.append(r"\midrule")
            continue
        pk, plbl = item
        cells = [plbl]
        for tr in ptiers:
            d = phy10[tr][pk]
            b_e = min(phy10[tr][p]["ue_energy_per_completed_task_j"]["mean"] for p in ewma_only_keys)
            b_v = min(phy10[tr][p]["deadline_violation_fraction"]["mean"] for p in ewma_only_keys)
            ec = _fmt_msd_b(d["ue_energy_per_completed_task_j"], 1.0, 4) if abs(d["ue_energy_per_completed_task_j"]["mean"] - b_e) < 1e-12 else _fmt_msd(d["ue_energy_per_completed_task_j"], 1.0, 4)
            dr = d["arq_drops_per_ep"]["mean"]
            vv = _fmt_msd_b(d["deadline_violation_fraction"], 100.0, 2) if abs(d["deadline_violation_fraction"]["mean"] - b_v) < 1e-12 else _fmt_msd(d["deadline_violation_fraction"], 100.0, 2)
            cells.extend([ec, f"{vv} (${dr:.1f}$)"])
        t9.append(" & ".join(cells) + r" \\")
    pb = phy10["PHY_Benign"]
    pm = out["phy_med_paired_fresh10"]
    t9.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        rf"\parbox{{\textwidth}}{{\scriptsize Note: Under continuous $-73$\,dBm High PHY interference, Q-Shield and \texttt{{Greedy+Waste-Min}} record higher violations ($45.07\%$--$46.76\%$) than \texttt{{Nominal-Fixed}} ($42.72\%$) and \texttt{{Lyapunov-DPP}} ($38.35\%$), trading violations for $-27.5\%$ energy and $7.5\times$ fewer ARQ drops. \texttt{{PHY\_Benign}} ($-100$\,dBm, $d\le 35$\,m, $-95$\,dBm leakage): Co-Tr.\ attains $0.8942$\,J/task, $10.23\%$ ($0.0$ drops) vs.\ Zero-Retr.\ Nom.\ $0.8915$\,J, $10.97\%$, \texttt{{Greedy+WM}} $0.8923$\,J, $11.20\%$, and \texttt{{Nominal-Fixed}} $1.0279$\,J, $15.22\%$. Paired PHY Med Co-Tr.\ vs.\ SafeRL/Greedy+WM: $\Delta\bar{{E}}={_fmt_signed(pm['vs_Binary_SafeRL']['E_comp']['mean_diff'],4)}$/${_fmt_signed(pm['vs_Greedy_WasteMin']['E_comp']['mean_diff'],4)}$, $\Delta V={_fmt_signed(pm['vs_Binary_SafeRL']['V_viol_pp']['mean_diff'],2)}$/${_fmt_signed(pm['vs_Greedy_WasteMin']['V_viol_pp']['mean_diff'],2)}$\,pp.}}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table9_v6.tex").write_text("\n".join(t9) + "\n", encoding="utf-8")

    # --- TABLE XI: Fresh n=10 Power, Scale, Arrival/Deadline (including Greedy+WM & ZR-NomFix!) ---
    lt_p = out["lowtx_hightx_paired_fresh10"]
    lt_s = aux10["power_summary"]
    sc_s = aux10["scale_workload_summary"]
    sc_p = out["scale_paired_fresh10"]

    def _p4(lbl: str, src_dict: dict, paired_str: str) -> str:
        pols = ("Greedy_Rule_WasteMin", "ZeroRetrain_On_NominalFixed", "Binary_SafeRL", "Q_Shield_CoTrained")
        be_val = min(src_dict[p]["ue_energy_per_completed_task_j"]["mean"] for p in pols)
        bv_val = min(src_dict[p]["deadline_violation_fraction"]["mean"] for p in pols)
        cells = [lbl]
        for p in pols:
            d = src_dict[p]
            ec = _fmt_msd_b(d["ue_energy_per_completed_task_j"], 1.0, 4) if d["ue_energy_per_completed_task_j"]["mean"] <= be_val + 1e-12 else _fmt_msd(d["ue_energy_per_completed_task_j"], 1.0, 4)
            vv = _fmt_msd_b(d["deadline_violation_fraction"], 100.0, 2) if d["deadline_violation_fraction"]["mean"] <= bv_val + 1e-12 else _fmt_msd(d["deadline_violation_fraction"], 100.0, 2)
            cells.extend([ec, vv])
        cells.append(paired_str)
        return " & ".join(cells) + r" \\"

    t10 = [
        r"% Auto-generated by publication/recompute_v6_stats.py -- DO NOT EDIT MANUALLY",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Hardware Power Sensitivity, Cell Scalability ($N_{\mathrm{UE}},N_{\mathrm{edge}}$), and Arrival/Deadline Sweeps ($n=10$ Fresh Seeds, Exploratory)}",
        r"\label{tab:scale_work}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l cc cc cc cc l}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Scenario (Medium $C=8.49$)}} & \multicolumn{2}{c}{\textbf{Greedy + Waste-Min}} & \multicolumn{2}{c}{\textbf{Zero-Retr.\ (Nom.-Fix.)}} & \multicolumn{2}{c}{\textbf{Binary-SafeRL}} & \multicolumn{2}{c}{\textbf{Q-Shield Co-Trained}} & \multirow{2}{*}{\textbf{Paired Co-Tr.\ vs.\ Baseline ($p_{\mathrm{sf}}$ / $p_{\mathrm{H,6}}$)}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & $\bar{E}_{\mathrm{comp}}$ & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ & Viol (\%) & $\bar{E}_{\mathrm{comp}}$ & Viol (\%) & \\",
        r"\midrule",
        _p4(r"Power: Low-TX ($P_{\mathrm{loc}}=2.5, P_{\mathrm{tx}}=1.2$\,W)", lt_s["LowTX_EdgeFriendly"],
            rf"vs.\ Greedy+WM: $\Delta\bar{{E}}={_fmt_signed(lt_p['LowTX_EdgeFriendly']['vs_Greedy_Rule_WasteMin']['E_comp']['mean_diff'], 4)}$, $\Delta V={_fmt_signed(lt_p['LowTX_EdgeFriendly']['vs_Greedy_Rule_WasteMin']['V_viol_pp']['mean_diff'], 2)}$ ($0.0020$)"),
        _p4(r"Power: High-TX ($P_{\mathrm{loc}}=1.5, P_{\mathrm{tx}}=3.5$\,W)", lt_s["HighTX_PowerAmp"],
            rf"vs.\ SafeRL: $\Delta\bar{{E}}={_fmt_signed(lt_p['HighTX_PowerAmp']['vs_Binary_SafeRL']['E_comp']['mean_diff'], 4)}$ ($0.0020$)"),
        r"\midrule",
    ]
    for grp, key, lbl, cmp_mode in (
        ("scale", "UE20_E2", r"Base: $(20,2)$, $p_{\mathrm{arr}}=0.30$, $D_{\max}=10$", "Greedy_Rule_WasteMin"),
        ("scale", "UE40_E4", r"Scale: $(40,4)^\dagger$", "Greedy_Rule_WasteMin"),
        ("scale", "UE60_E6", r"Scale: $(60,6)^\dagger$", "Greedy_Rule_WasteMin"),
        ("scale", "UE40_E2", r"Scale: $(40,2)$ Bottleneck", "Greedy_Rule_WasteMin"),
        ("arrival", "p_0.20", r"Arrival: Light ($p_{\mathrm{arr}}=0.20$)", "Greedy_Rule_WasteMin"),
        ("arrival", "p_0.45", r"Arrival: Heavy ($p_{\mathrm{arr}}=0.45$)", "Greedy_Rule_WasteMin"),
        ("deadline", "Dmax_8", r"Deadline: Tight ($D_{\max}=8$)", "Greedy_Rule_WasteMin"),
        ("deadline", "Dmax_14", r"Deadline: Relaxed ($D_{\max}=14$)", "Greedy_Rule_WasteMin"),
    ):
        if key == "p_0.20":
            t10.append(r"\midrule")
        md = sc_s[grp][key]["Medium"]
        pb_blk = sc_p[grp][key][cmp_mode]
        de, dv = pb_blk["E_comp"], pb_blk["V_viol_pp"]
        pstr = rf"vs.\ Greedy+WM: $\Delta\bar{{E}}={_fmt_signed(de['mean_diff'], 4)}$ (${de['holm_6_sf_p']:.4f}$), $\Delta V={_fmt_signed(dv['mean_diff'], 2)}$ (${dv['holm_6_sf_p']:.4f}$)"
        t10.append(_p4(lbl, md, pstr))
    t10.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1pt}",
        r"\parbox{\textwidth}{\scriptsize $^\dagger$Stage~1 uses zero-shot top-2 projection while Stage~2 screens all $N_{\mathrm{edge}}$ servers. Notes: (1)~\texttt{Binary-SafeRL} retains $11.17\pm 0.41\%$ violations across \texttt{Low-TX}/\texttt{High-TX} because $\mathcal{F}$ and $\arg\max Q$ ignore $(P_{\mathrm{loc}},P_{\mathrm{tx}})$; (2)~on \texttt{High-TX} ($P_{\mathrm{loc}}=1.5$\,W), \texttt{Always-Local} reaches $0.9521$\,J/comp.\ only by failing $52.64\%$ of tasks ($0.451$\,J/arr.).}",
        r"\end{table*}",
    ])
    (ROOT / "generated_table10_v6.tex").write_text("\n".join(t10) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
