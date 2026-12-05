"""Tests for classical and Phase-2 literature clustering baselines."""

import numpy as np
import pytest

from data.synthetic import generate_synth_hetero_reliability
from src.baselines import (
    CSPABaseline,
    DIVIGatingBaseline,
    GMM3WDCEBaseline,
    GMMBaseline,
    GPECBaseline,
    HierarchicalBaseline,
    KMeansBaseline,
    LWECBaseline,
    MCLABaseline,
    SCMaxBaseline,
    SDGCABaseline,
    SPECBaseline,
    SpectralBaseline,
    StandardConsensusBaseline,
)


ALL_BASELINES = [
    KMeansBaseline,
    HierarchicalBaseline,
    SpectralBaseline,
    GMMBaseline,
    StandardConsensusBaseline,
    CSPABaseline,
    MCLABaseline,
    LWECBaseline,
    SDGCABaseline,
    GPECBaseline,
    SCMaxBaseline,
    DIVIGatingBaseline,
    GMM3WDCEBaseline,
    SPECBaseline,
]


@pytest.mark.parametrize("cls", ALL_BASELINES)
def test_baseline_unified_interface(cls):
    X, _, _ = generate_synth_hetero_reliability(seed=7, n_samples=54, n_features=50)
    model = cls()
    model.fit(X, n_clusters=3, seed=42)
    labels = model.predict_labels()
    rel = model.get_reliability()
    assert labels.shape == (54,)
    assert labels.dtype.kind in ("i", "u")
    assert len(np.unique(labels)) >= 2
    assert isinstance(rel, dict)
    assert "runtime_sec" in rel
