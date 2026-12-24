"""Statistical inference and multiplicity-correction library for Q-Shield v3.

Implements seed-level (n=10) summary statistics, paired inference (Student-t CI,
Cohen's d_z, paired t-test, exact two-sided sign-flip permutation test, Wilcoxon
signed-rank test), and exact Holm-Bonferroni & Benjamini-Hochberg FDR adjustments
across predefined statistical families (F1..F7).
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import stats as sp_stats


def seed_stats_v3(values: Iterable[float]) -> dict:
    """Compute n, mean, sample SD (ddof=1), SE, and Student-t 95% CI on seed means."""
    a = np.asarray(list(values), dtype=float)
    n = int(len(a))
    if n == 0:
        raise ValueError("seed_stats_v3 requires at least one observation")
    if not np.all(np.isfinite(a)):
        raise ValueError("Non-finite values in seed_stats_v3")
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    se = float(sd / math.sqrt(n)) if n > 1 else 0.0
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    w = t_crit * se
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "se": se,
        "ci95": [m - w, m + w],
        "seed_means": a.tolist(),
    }


def paired_seed_stats_v3(a_vals: Iterable[float], b_vals: Iterable[float]) -> dict:
    """Exact paired seed-level inference on d = a - b."""
    a = np.asarray(list(a_vals), dtype=float)
    b = np.asarray(list(b_vals), dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    d = a - b
    base = seed_stats_v3(d.tolist())
    n = base["n"]
    m = base["mean"]
    sd = base["sd"]
    se = base["se"]

    if sd > 1e-15:
        cohens_dz = float(m / sd)
    elif abs(m) <= 1e-15:
        cohens_dz = 0.0
    else:
        cohens_dz = None

    if se > 1e-15 and n > 1:
        t_stat = float(m / se)
        parametric_p = float(2.0 * sp_stats.t.sf(abs(t_stat), df=n - 1))
    elif abs(m) <= 1e-15:
        t_stat = 0.0
        parametric_p = 1.0
    else:
        t_stat = None
        parametric_p = None

    if n <= 12:
        perms = np.array(
            [abs(np.dot(d, sg)) for sg in itertools.product((-1.0, 1.0), repeat=n)],
            dtype=float,
        )
        exact_signflip_p = float(np.mean(perms >= abs(d.sum()) - 1e-12))
    else:
        exact_signflip_p = parametric_p

    if not np.any(np.abs(d) > 1e-15):
        wilcoxon_p = 1.0
    else:
        try:
            wilcoxon_p = float(
                sp_stats.wilcoxon(d, alternative="two-sided", method="exact").pvalue
            )
        except Exception:
            try:
                wilcoxon_p = float(
                    sp_stats.wilcoxon(d, alternative="two-sided", method="auto").pvalue
                )
            except Exception:
                wilcoxon_p = None

    mean_b = float(np.mean(b))
    rel_pct = float(100.0 * m / mean_b) if abs(mean_b) > 1e-12 else None

    base.update(
        cohens_dz=cohens_dz,
        t_stat=t_stat,
        parametric_p=parametric_p,
        exact_signflip_p=exact_signflip_p,
        wilcoxon_p=wilcoxon_p,
        relative_change_pct=rel_pct,
    )
    return base


def holm_bonferroni(p_values: Iterable[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise adjusted p-values."""
    p = np.asarray(list(p_values), dtype=float)
    m = len(p)
    if m == 0:
        return []
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite p-values passed to holm_bonferroni")
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for r, idx in enumerate(order):
        val = (m - r) * p[idx]
        running_max = min(1.0, max(running_max, val))
        adj_sorted[r] = running_max
    out = np.empty(m, dtype=float)
    out[order] = adj_sorted
    return out.tolist()


def benjamini_hochberg(p_values: Iterable[float]) -> list[float]:
    """Step-up Benjamini-Hochberg FDR q-values."""
    p = np.asarray(list(p_values), dtype=float)
    m = len(p)
    if m == 0:
        return []
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite p-values passed to benjamini_hochberg")
    order = np.argsort(p, kind="mergesort")
    adj_sorted = np.empty(m, dtype=float)
    running_min = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        val = (m / float(r + 1)) * p[idx]
        running_min = min(1.0, min(running_min, val))
        adj_sorted[r] = running_min
    out = np.empty(m, dtype=float)
    out[order] = adj_sorted
    return out.tolist()


def adjust_family_blocks(
    blocks: list[dict],
    family_name: str,
    *,
    global_mode: bool = False,
) -> dict:
    """Attach Holm-Bonferroni & BH-FDR adjustments across a list of paired blocks."""
    m = len(blocks)
    if m == 0:
        return {"family": family_name, "m": 0}
    sf_ps = [float(b["exact_signflip_p"]) for b in blocks]
    t_ps = [
        float(b["parametric_p"]) if b.get("parametric_p") is not None else float(b["exact_signflip_p"])
        for b in blocks
    ]

    q_bh_sf = benjamini_hochberg(sf_ps)
    q_bh_t = benjamini_hochberg(t_ps)

    if global_mode:
        for blk, qsf, qt in zip(blocks, q_bh_sf, q_bh_t):
            blk["q_bh_global_signflip"] = qsf
            blk["q_bh_global_t"] = qt
        return {
            "family": family_name,
            "m": m,
            "signflip_fdr05_rejections": int(sum(q <= 0.05 for q in q_bh_sf)),
            "parametric_fdr05_rejections": int(sum(q <= 0.05 for q in q_bh_t)),
        }

    p_holm_sf = holm_bonferroni(sf_ps)
    p_holm_t = holm_bonferroni(t_ps)
    for blk, hsf, qsf, ht, qt in zip(blocks, p_holm_sf, q_bh_sf, p_holm_t, q_bh_t):
        blk["multiplicity_family"] = family_name
        blk["multiplicity_m"] = m
        blk["p_holm_signflip"] = hsf
        blk["q_bh_signflip"] = qsf
        blk["p_holm_t"] = ht
        blk["q_bh_t"] = qt
    return {
        "family": family_name,
        "m": m,
        "holm_signflip_rejections": int(sum(p <= 0.05 for p in p_holm_sf)),
        "bh_signflip_rejections": int(sum(q <= 0.05 for q in q_bh_sf)),
        "holm_t_rejections": int(sum(p <= 0.05 for p in p_holm_t)),
        "bh_t_rejections": int(sum(q <= 0.05 for q in q_bh_t)),
    }


def finalize_global_fdr_v3(evid_dir: Path) -> dict:
    """Apply F7_Global_FDR across ALL paired statistical blocks in evidence_v3/."""
    targets = [
        (evid_dir / "unified_stress_benchmark_10seed_v3.json", "top_paired"),
        (evid_dir / "dynamic_traffic_trace_10seed_v3.json", "top_paired"),
        (evid_dir / "qshield_ablation_sensitivity_robustness_v3.json", "ablation_deltas"),
        (evid_dir / "eh_v3_10seed_stratified_v3.json", "eh_regimes"),
        (evid_dir / "phy_mac_validation_10seed_v3.json", "top_paired"),
        (evid_dir / "nonideal_eh_sensitivity_v3.json", "b2_paired"),
    ]
    loaded = []
    all_blocks = []

    def collect_metric_map(cmap: dict) -> None:
        for comp_data in cmap.values():
            for blk in comp_data.values():
                if isinstance(blk, dict) and "seed_means" in blk and "exact_signflip_p" in blk:
                    all_blocks.append(blk)

    for path, kind in targets:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        loaded.append((path, data))
        if kind == "top_paired":
            for cmap in data["paired_comparisons"].values():
                collect_metric_map(cmap)
        elif kind == "ablation_deltas":
            for cmap in data["ablation_ladder"]["incremental_deltas"].values():
                collect_metric_map(cmap)
        elif kind == "eh_regimes":
            for rdata in data["regimes"].values():
                for cmap in rdata["paired_comparisons"].values():
                    collect_metric_map(cmap)
        elif kind == "b2_paired":
            for st_map in data["paired_comparisons"].values():
                for cmap in st_map.values():
                    collect_metric_map(cmap)

    summary = adjust_family_blocks(all_blocks, "F7_Global_FDR", global_mode=True)
    for path, data in loaded:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    (evid_dir / "global_fdr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
