"""Unit tests for dataset loading, standardization, and synthetic generators."""

import json
from pathlib import Path
import numpy as np
import pytest

from data.loader import load_dataset
from data.synthetic import generate_synth_batch_shift, generate_synth_hetero_reliability, generate_synth_sparse_highdim

ROOT = Path(__file__).resolve().parent.parent


def test_all_eight_datasets_load_and_standardize():
    summary = json.loads((ROOT / "data" / "dataset_summary.json").read_text(encoding="utf-8"))
    assert len(summary) == 8
    for name, info in summary.items():
        X, y = load_dataset(name, standardize=True)
        assert X.shape == (info["n_samples"], info["n_features"])
        assert len(y) == info["n_samples"]
        assert len(np.unique(y)) == info["n_classes"]
        assert np.all(np.isfinite(X))
        assert abs(float(X.mean())) < 1e-6


def test_max_features_cap():
    X, y = load_dataset("leukemia", standardize=True, max_features=200)
    assert X.shape == (72, 200)
    assert len(y) == 72


def test_synthetic_generators_deterministic():
    X1, y1, m1 = generate_synth_sparse_highdim(seed=42, n_samples=40, n_features=60, n_informative=10, n_classes=2)
    X2, y2, m2 = generate_synth_sparse_highdim(seed=42, n_samples=40, n_features=60, n_informative=10, n_classes=2)
    assert np.allclose(X1, X2)
    assert np.array_equal(y1, y2)
    assert m1["informative_indices"] == m2["informative_indices"]

    Xb, yb, mb = generate_synth_batch_shift(seed=43, n_samples=60, n_features=50, n_informative=10)
    assert Xb.shape == (60, 50)
    assert len(mb["batch_labels"]) == 60

    Xh, yh, _ = generate_synth_hetero_reliability(seed=44, n_samples=60, n_features=50, n_informative=20)
    assert Xh.shape == (60, 50)
    assert len(np.unique(yh)) == 3
