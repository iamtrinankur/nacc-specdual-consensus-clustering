"""One-command end-to-end Master Prompt 3 runner (`experiments_v3/run_all.py`).

Usage:
  python -u experiments_v3/run_all.py --quick   # Verify tests, SHA-256 hashes & integrity scripts
  python -u experiments_v3/run_all.py --workers 12  # Full reproduction of Phases 2, 4, 6 & PDFs
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(f"[run_all_v3] Executing: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), check=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--quick", action="store_true", help="Skip long compute loops; verify tests and result integrity")
    args = parser.parse_args()

    py = sys.executable
    _run([py, "-m", "pytest", "tests/", "-q"])

    if not args.quick:
        _run([py, "-u", "data_v3/download_and_prepare_v3.py"])
        _run([py, "-u", "experiments_v3/run_phase2_diagnosis.py", "--workers", str(args.workers)])
        _run([py, "-u", "experiments_v3/run_phase4_dev.py", "--workers", str(args.workers)])
        _run([py, "-u", "experiments_v3/run_phase6_heldout.py", "--workers", str(args.workers)])
        _run([py, "-u", "experiments_v3/export_v3_pdfs.py"])

    _run([py, "-u", "experiments/verify_results_integrity.py"])
    _run([py, "-u", "experiments_v2/verify_results_integrity_v2.py"])
    _run([py, "-u", "experiments_v3/verify_results_integrity_v3.py"])
    print("[run_all_v3] All checks passed.", flush=True)


if __name__ == "__main__":
    main()
