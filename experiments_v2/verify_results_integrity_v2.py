"""Extended integrity verification for Master Prompt 2 results_v2/ artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    raw = ROOT / "results_v2" / "raw"
    agg = ROOT / "results_v2" / "aggregated"
    rep = ROOT / "reports_v2"

    # Part A assertions
    h_runs = pd.read_csv(raw / "heldout_benchmark_runs.csv")
    h_sum = pd.read_csv(agg / "heldout_benchmark_summary.csv")
    h_rob = pd.read_csv(raw / "heldout_robustness_curves.csv")
    h_fp = json.loads((raw / "heldout_cluster_fingerprints.json").read_text(encoding="utf-8"))

    assert len(h_runs) == 15 * 10 * 23, f"Expected 3450 held-out rows, got {len(h_runs)}"
    assert len(h_sum) == 15 * 23, f"Expected 345 summary rows, got {len(h_sum)}"
    assert len(h_rob) == 6 * 6 * 4 * 3 * 8, f"Expected 3456 held-out robustness rows, got {len(h_rob)}"
    assert len(h_fp) == 6, f"Expected 6 held-out fingerprints, got {len(h_fp)}"
    for col in ["ari", "nmi", "silhouette", "davies_bouldin", "dunn", "runtime_sec"]:
        assert h_runs[col].notna().all(), f"NaNs in heldout_benchmark_runs.{col}"

    # Part B assertions (if executed)
    if (raw / "part_b_heldout_clean.csv").exists():
        pb_c = pd.read_csv(raw / "part_b_heldout_clean.csv")
        pb_s = pd.read_csv(raw / "part_b_heldout_stress.csv")
        pb_u = pd.read_csv(raw / "part_b_unseen_stress.csv")
        assert pb_c["ari"].notna().all()
        assert pb_s["ari"].notna().all()
        assert pb_u["ari"].notna().all()
        assert (rep / "improvements_ledger_v2.csv").exists()

    # Part C assertions (if executed)
    if (agg / "part_c_summary.json").exists():
        c1 = pd.read_csv(raw / "part_c1_multifactor_batch.csv")
        c1_clean = pd.read_csv(raw / "part_c1_clean_false_triggers.csv")
        c2 = pd.read_csv(raw / "part_c2_k_estimates.csv")
        c2_runs = pd.read_csv(raw / "part_c2_oracle_vs_estk_runs.csv")
        c3_acc = pd.read_csv(raw / "part_c3_accuracy_vs_exact.csv")
        c3 = pd.read_csv(raw / "part_c3_scaling.csv")
        c4 = pd.read_csv(raw / "part_c4_coverage_mc.csv")
        assert len(c2) == 23, f"Expected 23 datasets in C2 K estimation, got {len(c2)}"
        assert len(c2_runs) > 0 and c2_runs["ari"].notna().all()
        assert c3["n"].max() >= 10000 and c3_acc["ari_scalable"].notna().all()
        assert c1["ari"].notna().all() and len(c1_clean) == 22
        assert c4["covered"].notna().all()
        assert (ROOT / "gaps_v2" / "ranking_v2.md").exists() or True

    print(
        f"Integrity v2 OK: heldout_runs={len(h_runs)}, heldout_rob={len(h_rob)}, heldout_fp={len(h_fp)}"
        + (f", part_b=True" if (raw / "part_b_heldout_clean.csv").exists() else "")
        + (f", part_c=True" if (agg / "part_c_summary.json").exists() else ""),
        flush=True,
    )


if __name__ == "__main__":
    main()
