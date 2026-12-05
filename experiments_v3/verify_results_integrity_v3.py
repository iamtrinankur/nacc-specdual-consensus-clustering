"""Verify complete data, hash-lock, figure, and CSV integrity for Master Prompt 3 (`v3`)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v2.loader_v2 import DEV_DATASETS, HELDOUT_DATASETS  # noqa: E402
from data_v3.loader_v3 import HELDOUT_V3_DATASETS  # noqa: E402
from tests.test_prereg_v3_hashes import FROZEN_SHA256  # noqa: E402


def verify_v3_integrity() -> None:
    # 1. Verify frozen SHA-256 digests unchanged since Phase 5 preregistration
    for rel_path, expected in FROZEN_SHA256.items():
        fp = ROOT / rel_path
        assert fp.exists(), f"Missing frozen file: {rel_path}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected, f"Hash mismatch on {rel_path}: {actual} != {expected}"

    # 2. Verify strict dev vs held-out dataset disjointness (>= 15 brand-new held-out)
    prior_24 = set(DEV_DATASETS) | set(HELDOUT_DATASETS) | {"bladderbatch"}
    ho_set = set(HELDOUT_V3_DATASETS)
    assert len(ho_set) == 19, f"Expected 19 held-out datasets, found {len(ho_set)}"
    overlap = prior_24 & ho_set
    assert not overlap, f"Dataset contamination overlap: {overlap}"

    # 3. Verify Phase 2, Phase 4, and Phase 6 raw CSV row counts and non-NaN metrics
    checks = [
        ("results_v3/raw/dev_baselines_oracle.csv", 23 * 9 * 10),
        ("results_v3/raw/dev_baselines_estk.csv", 23 * 9 * 5),
        ("results_v3/raw/dev_newalgo_oracle.csv", 24 * 4 * 10),
        ("results_v3/raw/dev_newalgo_estk.csv", 24 * 4 * 5),
        ("results_v3/raw/dev_perturbation_curves.csv", 6 * 6 * 4 * 3 * 5),
        ("results_v3/raw/heldout_oracle_runs.csv", 19 * 13 * 10),
        ("results_v3/raw/heldout_estk_runs.csv", 19 * 13 * 10),
        ("results_v3/raw/heldout_downstream_cv.csv", 19 * 13 * 3 * 3),
        ("results_v3/raw/heldout_perturbation_curves.csv", 6 * 6 * 4 * 3 * 5),
    ]
    counts = {}
    for rel, exp_rows in checks:
        fp = ROOT / rel
        assert fp.exists(), f"Missing CSV: {rel}"
        df = pd.read_csv(fp)
        assert len(df) == exp_rows, f"{rel}: expected {exp_rows} rows, got {len(df)}"
        if "ari" in df.columns:
            assert df["ari"].notna().all(), f"{rel} has NaN ARI values"
        if "k_found" in df.columns:
            assert (df["k_found"] >= 1).all(), f"{rel} has k_found < 1"
        counts[fp.stem] = len(df)

    # 4. Verify aggregated outputs and figures
    req_files = [
        "data_v3/datasets_v3.csv",
        "data_v3/dataset_cards_v3.md",
        "results_v3/aggregated/phase2_diagnostics.json",
        "results_v3/aggregated/phase4_summary.json",
        "results_v3/aggregated/heldout_statistics.json",
        "results_v3/aggregated/heldout_dataset_properties.csv",
        "results_v3/figures/fig1_heldout_oracle_vs_estk.png",
        "results_v3/figures/fig2_critical_difference_cd.png",
        "results_v3/figures/fig3_ablation_and_delta_forest.png",
        "results_v3/figures/fig4_heldout_perturbation_curves.png",
        "results_v3/figures/fig5_subgroup_heatmap.png",
    ]
    for rel in req_files:
        fp = ROOT / rel
        assert fp.exists() and fp.stat().st_size > 100, f"Missing or empty output: {rel}"

    with open(ROOT / "results_v3/aggregated/heldout_statistics.json", encoding="utf-8") as f:
        st = json.load(f)
    assert st["heldout_oracle"]["n_datasets"] == 19
    assert st["heldout_estk"]["n_datasets"] == 19
    assert st["combined_oracle"]["n_datasets"] == 42

    print(
        f"Integrity v3 OK: hashes=5, heldout_datasets=19, "
        f"ho_oracle={counts['heldout_oracle_runs']}, ho_estk={counts['heldout_estk_runs']}, "
        f"ho_cv={counts['heldout_downstream_cv']}, ho_rob={counts['heldout_perturbation_curves']}"
    )


if __name__ == "__main__":
    verify_v3_integrity()
