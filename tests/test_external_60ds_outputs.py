"""Integrity tests for the External 60-Dataset benchmark artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_external_60ds_raw_schema_and_coverage() -> None:
    raw_path = ROOT / "results" / "external_60ds_raw.csv"
    df = pd.read_csv(raw_path)

    expected_cols = [
        "dataset", "source", "kind", "subgroup", "n_samples", "n_features_raw",
        "n_features_clean", "k_true", "k_mode", "seed", "method", "family",
        "status", "error_msg", "k_hat", "k_abs_err", "ari", "nmi", "noise_frac",
        "runtime_sec", "peak_mem_mb", "used_landmark_wrapper", "landmark_m",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 5190
    assert df["dataset"].nunique() == 60
    assert (df["status"] == "memory_limit").sum() == 0
    assert (df["status"] == "error").sum() == 0


def test_external_60ds_landmark_boundary_enforced() -> None:
    df = pd.read_csv(ROOT / "results" / "external_60ds_raw.csv")
    small_n = df[df["n_samples"] <= 3000]
    assert (~small_n["used_landmark_wrapper"].astype(bool)).all(), "Landmark wrapper must never activate for n <= 3,000"

    large_lm = df[df["used_landmark_wrapper"].astype(bool)]
    assert len(large_lm) > 0
    assert (large_lm["n_samples"] > 3000).all()
    assert (large_lm["landmark_m"] == 1500).all()


def test_external_60ds_completion_counts() -> None:
    df = pd.read_csv(ROOT / "results" / "external_60ds_raw.csv")
    fk_ok = df[(df["k_mode"] == "fixed_k") & (df["status"] == "ok")].groupby("method")["dataset"].nunique()
    for m in ["specdual_ec", "specdual_uniform", "specdual_noscreen", "specdual_euconly", "NACC_Auto", "NACC_Scalable", "safe_hc", "kmeans", "gmm"]:
        assert fk_ok[m] == 60, f"Expected 60/60 fixed_k completion for {m}, got {fk_ok[m]}"

    uk_ok = df[(df["k_mode"] == "unknown_k") & (df["status"] == "ok")].groupby("method")["dataset"].nunique()
    for m in ["specdual_ec", "specdual_uniform", "safe_hc", "sc3_bulk", "kmeans", "spectral", "agglomerative", "monti_cc", "cohirf"]:
        assert uk_ok[m] == 60, f"Expected 60/60 unknown_k completion for {m}, got {uk_ok[m]}"


def test_external_60ds_reports_and_telemetry_exist() -> None:
    telem = json.loads((ROOT / "results" / "external_60ds_telemetry.json").read_text(encoding="utf-8"))
    assert telem["landmark_threshold_n"] == 3000
    assert telem["landmark_m"] == 1500
    assert (ROOT / "results" / "external_60ds_comparison.md").stat().st_size > 10_000
    assert (ROOT / "reports" / "external_60ds_technical_briefing.pdf").stat().st_size > 100_000
    for fig in ["fig1_dataset_landscape.png", "fig2_ari_rankings_heatmap.png", "fig3_kerr_and_runtime.png"]:
        assert (ROOT / "results" / "figures_60ds" / fig).exists()
