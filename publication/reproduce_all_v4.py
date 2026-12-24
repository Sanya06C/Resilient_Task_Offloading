"""One-command reproduction runner & auditor for Q-Shield v4.

Usage:
  python publication/reproduce_all_v4.py --verify-only       # Verify v3+v4 archives, unit tests, refs, and regenerate tables/figures (<15s)
  python publication/reproduce_all_v4.py --full              # Also re-run v4 simulation additions before verifying & building paper assets
  python publication/reproduce_all_v4.py --full --include-v3-phy  # Also re-run v3 PHY/MAC, non-ideal EH, scalability & CPU audit (~20 min)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PUB = Path(__file__).resolve().parent
PY = sys.executable


def _run(cmd: list[str], desc: str) -> None:
    print(f"[reproduce_all_v4] {desc}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if res.returncode != 0:
        raise SystemExit(f"Failed ({res.returncode}): {desc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true", default=True, help="Verify archives, unit tests, references, and build tables/figures.")
    group.add_argument("--full", action="store_true", help="Re-run v4 validation additions, then verify and build all paper assets.")
    parser.add_argument("--include-v3-phy", action="store_true", help="When combined with --full, also re-run Branch A2 PHY/MAC, non-ideal EH, and scalability sweeps (Table IX & X).")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    _run(
        [PY, "-m", "unittest", "test_accounting", "test_q_shield", "test_v3_extensions", "test_stress_aware_selector", "-v"],
        "Unit tests",
    )
    if args.full:
        if args.include_v3_phy:
            _run([PY, "run_physical_and_scale_validation.py", "--workers", str(args.workers), "--episodes", "20"], "v3 PHY/MAC, EH, scalability & compute audit")
        _run([PY, "run_v4_validation_additions.py", "--workers", str(args.workers)], "v4 validation experiments")

    _run([PY, "publication/check_evidence_v4.py"], "Evidence v3 + v4 integrity audit")

    recomp_v4 = PUB / "recompute_v4_stats.py"
    if recomp_v4.exists():
        _run([PY, str(recomp_v4)], "Recompute v4 confirmatory/exploratory statistics")

    gen_v4 = PUB / "generate_v4plus_figures.py"
    if gen_v4.exists():
        _run([PY, str(gen_v4)], "Generate v4-audited figures")

    print("[reproduce_all_v4] ALL STEPS SUCCEEDED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
