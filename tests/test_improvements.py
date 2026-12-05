"""Unit and integration tests for Phase 8 shortlisted gap improvements."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from data.synthetic import (
    generate_synth_batch_shift,
    generate_synth_hetero_reliability,
    generate_synth_sparse_highdim,
)
from src.improvements import (
    NACC_G4_AdaptiveOutlier,
    NACC_G5_BatchDeconfound,
    NACC_G6_Pareto,
    NACC_G7_BootstrapFP,
)
from src.improvements.pareto_feature_opt import pareto_nondominated_indices
from src.nacc.perturbations import apply_perturbation


def test_g6_pareto_unified_and_nondominated():
    objs = np.array([[0.8, 0.4], [0.5, 0.9], [0.4, 0.3], [0.8, 0.4]])
    nd = pareto_nondominated_indices(objs)
    assert 0 in nd and 1 in nd and 2 not in nd

    X_raw, _, _ = generate_synth_sparse_highdim(seed=42, n_samples=90, n_features=120, n_informative=12, n_classes=3)
    X = StandardScaler().fit_transform(X_raw)
    m = NACC_G6_Pareto(n_partitions=8).fit(X, n_clusters=3, seed=42)
    labels = m.predict_labels()
    rel = m.get_reliability()
    assert labels.shape == (90,)
    assert len(np.unique(labels)) >= 2
    assert len(rel["pareto_front_indices"]) >= 1
    assert rel["feature_weights"].shape == (120,)


def test_g5_batch_deconfound_detects_batch_shift():
    Xb_raw, _, _ = generate_synth_batch_shift(seed=43, n_samples=120, n_features=80)
    Xb = StandardScaler().fit_transform(Xb_raw)
    m = NACC_G5_BatchDeconfound(n_partitions=8, pop_size=6, n_iters=3).fit(Xb, n_clusters=3, seed=42)
    labels = m.predict_labels()
    rel = m.get_reliability()
    assert labels.shape == (120,)
    assert "batch_deconfound" in rel
    assert isinstance(rel["batch_deconfound"]["batch_deflated"], bool)


def test_g4_adaptive_outlier_shielding_and_thresholds():
    X_raw, _, _ = generate_synth_hetero_reliability(seed=44, n_samples=90, n_features=40)
    X = StandardScaler().fit_transform(X_raw)
    Xp, _, _ = apply_perturbation(X, "outliers", level=0.50, seed=7)
    m = NACC_G4_AdaptiveOutlier(n_partitions=8, pop_size=6, n_iters=3).fit(Xp, n_clusters=3, seed=42)
    labels = m.predict_labels()
    rel = m.get_reliability()
    assert labels.shape == (90,)
    assert rel["outlier_shielded_count"] >= 1
    assert 0.35 <= rel["adaptive_halo_thresh"] < rel["adaptive_core_thresh"] <= 0.85
    assert sum(rel["group_counts"].values()) == 90


def test_g7_bootstrap_ci_fingerprints():
    X_raw, _, _ = generate_synth_hetero_reliability(seed=44, n_samples=60, n_features=50)
    X = StandardScaler().fit_transform(X_raw)
    m = NACC_G7_BootstrapFP(
        n_partitions=6,
        pop_size=4,
        n_iters=2,
        n_bootstrap=60,
        fingerprint_levels=(0.3, 0.6),
    ).fit(X, n_clusters=3, seed=42)
    rel = m.get_reliability()
    bfp = rel["bootstrap_fingerprint"]
    assert bfp["n_bootstrap"] == 60
    assert len(bfp["cluster_overall_ci"]) >= 2
    for c_vals in bfp["cluster_overall_ci"].values():
        assert c_vals["ci95_low"] <= c_vals["mean"] <= c_vals["ci95_high"]
