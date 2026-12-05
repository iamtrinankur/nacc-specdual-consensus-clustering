"""Integrity assertion check for Phase 5 experimental artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    raw = pd.read_csv(ROOT / "results" / "raw" / "benchmark_runs.csv")
    agg = pd.read_csv(ROOT / "results" / "aggregated" / "benchmark_summary.csv")
    rob = pd.read_csv(ROOT / "results" / "raw" / "robustness_curves.csv")
    fp = json.loads((ROOT / "results" / "raw" / "cluster_fingerprints.json").read_text(encoding="utf-8"))

    assert len(raw) == 8 * 10 * 23, f"Expected 1840 benchmark rows, got {len(raw)}"
    assert len(agg) == 8 * 23, f"Expected 184 summary rows, got {len(agg)}"
    assert len(rob) == 6 * 6 * 4 * 3 * 8, f"Expected 3456 robustness rows, got {len(rob)}"
    assert len(fp) == 8, f"Expected 8 cluster fingerprints, got {len(fp)}"

    for col in ["ari", "nmi", "silhouette", "davies_bouldin", "dunn", "runtime_sec"]:
        assert raw[col].notna().all(), f"NaNs found in {col}"

    print(
        f"Integrity OK: benchmark_runs={len(raw)}, summary={len(agg)}, "
        f"robustness={len(rob)}, fingerprints={len(fp)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
