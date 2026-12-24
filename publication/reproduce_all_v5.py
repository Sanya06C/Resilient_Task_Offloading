"""One-command v5.1 verification, statistical recomputation, and figure regeneration runner.

Usage:
  python publication/reproduce_all_v5.py --verify-only   # Verify unit tests, archives, and rebuild Tables III-XI + Figures (<15s)
  python publication/reproduce_all_v5.py --full          # Also re-run v5 + v5.1 fresh simulation suites before verifying & building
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
    print(f"[reproduce_all_v5] {desc}: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if res.returncode != 0:
        raise SystemExit(f"Failed ({res.returncode}): {desc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify-only", action="store_true", default=True)
    group.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    _run(
        [PY, "-m", "unittest", "test_accounting", "test_q_shield", "test_v3_extensions", "test_stress_aware_selector", "-v"],
        "Unit tests",
    )
    if args.full:
        _run([PY, "run_v5_experiments.py", "--part", "all", "--workers", str(args.workers), "--episodes", "20"], "v5 static/ablation suite")
        _run([PY, "run_v5_fresh_aux.py", "--workers", str(args.workers), "--episodes", "20"], "v5.1 matched-Pareto & fresh-aux suite")

    _run([PY, "publication/check_evidence_v4.py"], "Evidence v3 + v4 integrity audit")
    _run([PY, str(PUB / "recompute_v5_stats.py")], "Recompute n=25 confirmatory (m=24) + 352-contrast F1 + fresh aux stats & Tables III-XI")
    _run([PY, str(PUB / "generate_v5_figures.py")], "Generate v5.1 figures (PDF + PNG)")

    print("[reproduce_all_v5] ALL STEPS SUCCEEDED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
