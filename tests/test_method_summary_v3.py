"""Verification tests for results_v3/tables/method_summary_v3.csv and supporting tables."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "results_v3" / "tables"

EXACT_HEADER = [
    "k_regime",
    "method_id",
    "completion_rate",
    "ari_itc_mean",
    "nmi_itc_mean",
    "stab_ari_pairwise_itc",
    "silhouette_input_mean",
    "runtime_sec_median",
    "peak_memory_mb_median",
]

EXPECTED_METHODS = {
    "sc3_bulk",
    "gmm",
    "agglomerative",
    "kmeans",
    "monti_cc",
    "safe_hc",
    "spectral",
    "cohirf",
    "hdbscan",
    "specdual_ec",
    "specdual_noscreen",
    "specdual_uniform",
    "specdual_euconly",
}


def test_method_summary_v3_exact_schema_and_audit():
    csv_path = TABLES_DIR / "method_summary_v3.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    with open(csv_path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == EXACT_HEADER, f"Header mismatch: {header} != {EXACT_HEADER}"

    df = pd.read_csv(csv_path)
    assert len(df) == 26, f"Expected 26 rows (2 regimes x 13 methods), got {len(df)}"
    assert set(df["k_regime"]) == {"fixed_k", "unknown_k"}
    assert set(df["method_id"]) == EXPECTED_METHODS
    assert ((df["completion_rate"] >= 0.0) & (df["completion_rate"] <= 1.0)).all()
    # Every method has >=6 completed multi-cluster datasets so zero unexplained blanks exist in summary
    assert df.notna().all().all(), f"Unexpected NaNs in {csv_path}: {df[df.isna().any(axis=1)]}"

    # Verify supporting tables & artifacts exist cleanly
    by_ds = pd.read_csv(TABLES_DIR / "method_by_dataset_v3.csv")
    ranks = pd.read_csv(TABLES_DIR / "method_ranks_v3.csv")
    stats = pd.read_csv(TABLES_DIR / "method_stats_v3.csv")
    assert len(by_ds) == 2 * 13 * 19
    assert len(ranks) == 26
    assert len(stats) == 2 * (1 + 12)
    assert (TABLES_DIR / "method_summary_v3.md").exists()
    assert (TABLES_DIR / "method_summary_v3.tex").exists()
    assert (TABLES_DIR / "NOTES.md").exists()

    # Cross-check 3 summary cells directly against raw held-out run CSVs
    ro = pd.read_csv(ROOT / "results_v3" / "raw" / "heldout_oracle_runs.csv")
    re = pd.read_csv(ROOT / "results_v3" / "raw" / "heldout_estk_runs.csv")

    for reg, raw_df, mid in [
        ("fixed_k", ro, "specdual_ec"),
        ("unknown_k", re, "sc3_bulk"),
        ("fixed_k", ro, "hdbscan"),
    ]:
        sub = raw_df[raw_df["method"] == mid].copy()
        comp = ~((sub["method"] == "hdbscan") & (sub["noise_frac"] >= 1.0 - 1e-9))
        sub["ari_itc"] = np.where(comp, sub["ari"], 0.0)
        ari_exp = round(float(sub.groupby("dataset")["ari_itc"].mean().mean()), 4)
        rt_exp = round(float(sub.loc[comp, "runtime_sec"].median()), 2)
        row = df[(df["k_regime"] == reg) & (df["method_id"] == mid)].iloc[0]
        assert np.isclose(row["ari_itc_mean"], ari_exp, atol=1e-4)
        assert np.isclose(row["runtime_sec_median"], rt_exp, atol=1e-2)
