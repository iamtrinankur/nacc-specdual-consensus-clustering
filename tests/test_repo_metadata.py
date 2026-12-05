"""Metadata and configuration consistency tests."""

import csv
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_benchmark_config_valid():
    cfg = yaml.safe_load((ROOT / "configs" / "benchmark.yaml").read_text(encoding="utf-8"))
    assert len(cfg["datasets"]) == 8
    assert len(cfg["seeds"]) == 10
    assert len(cfg["robustness"]["perturbation_types"]) == 6


def test_literature_and_dataset_csv_nonempty():
    with open(ROOT / "literature" / "papers.csv", encoding="utf-8") as f:
        papers = list(csv.DictReader(f))
    assert len(papers) >= 40
    buckets = {p["time_bucket"] for p in papers}
    assert {"Archived/Foundational", "Late 2025", "Early 2026", "Late 2026"}.issubset(buckets)

    with open(ROOT / "data" / "datasets.csv", encoding="utf-8") as f:
        dsets = list(csv.DictReader(f))
    assert len(dsets) == 8
