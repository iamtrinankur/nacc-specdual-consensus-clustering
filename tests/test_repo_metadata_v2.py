"""Repository metadata, preregistration hash-lock, and v2 artifact tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def _sha16(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()[:16]


def test_v2_dataset_catalog_and_cards() -> None:
    df = pd.read_csv(ROOT / "data_v2" / "datasets_v2.csv")
    assert len(df) == 15
    assert (df["n_samples"] >= 50).all()
    assert (df["n_classes"] >= 2).all()
    assert (ROOT / "data_v2" / "dataset_cards_v2.md").exists()
    assert (ROOT / "data_v2" / "raw" / "bladder-expr.txt").exists()
    assert (ROOT / "data_v2" / "processed" / "bladderbatch.npz").exists()


def test_preregistered_frozen_hashes_unchanged() -> None:
    expected = {
        "configs/benchmark.yaml": "c74dd77385e1d00b",
        "experiments/registry.py": "7eb724238748855c",
        "src/nacc/pipeline.py": "1a214cd3f011aee2",
        "src/extensions_v2/auto_nacc.py": "5f64ea73f2d9f579",
        "src/extensions_v2/multifactor_batch.py": "447e8fd6f76fa8ec",
        "src/extensions_v2/k_estimation.py": "c7d4f361cc598fcf",
        "src/extensions_v2/scalable_consensus.py": "1d45cc4f7abc82b2",
        "src/extensions_v2/coverage_bootstrap.py": "08c4173a86473d20",
        "data_v2/synthetic_batch_v2.py": "9a16683b89605521",
    }
    for rel, prefix in expected.items():
        assert _sha16(rel) == prefix, f"Frozen hash mismatch for {rel}"


def test_updated_literature_and_v2_reports() -> None:
    papers = pd.read_csv(ROOT / "literature" / "papers.csv")
    assert len(papers) >= 70
    assert (ROOT / "reports_v2" / "prereg.md").exists()
    assert (ROOT / "reports_v2" / "part_a_statistical_strengthening.md").exists()
    assert (ROOT / "reports_v2" / "part_b_extensions_revalidation.md").exists()
    assert (ROOT / "reports_v2" / "part_c_open_gaps.md").exists()
    assert (ROOT / "reports_v2" / "conclusion_v2.md").exists()
    assert (ROOT / "reports_v2" / "deviations.md").exists()
    assert (ROOT / "reports_v2" / "improvements_ledger_v2.csv").exists()
    assert (ROOT / "gaps_v2" / "ranking_v2.md").exists()
    assert (ROOT / "gaps_v2" / "verification_log.md").exists()
