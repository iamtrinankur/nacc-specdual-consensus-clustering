"""One-command Part A pipeline runner (data prep -> held-out benchmarks -> held-out robustness -> statistical analysis)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(f"[run_part_a] Executing: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    _run([sys.executable, "-u", "data_v2/download_and_prepare_v2.py"])
    _run([sys.executable, "-u", "experiments_v2/run_part_a_benchmarks.py", "--workers", "16"])
    _run([sys.executable, "-u", "experiments_v2/run_part_a_robustness.py", "--workers", "6"])
    _run([sys.executable, "-u", "experiments_v2/analyze_part_a.py"])


if __name__ == "__main__":
    main()
