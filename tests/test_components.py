"""Unit and integration tests for NACC core components and variants V1-V6."""

import numpy as np
import pytest

from data.synthetic import generate_synth_hetero_reliability, generate_synth_sparse_highdim
from src.nacc import NACC
from src.nacc.base_clustering import compute_divi_feature_gates, generate_noise_aware_base_partitions
from src.nacc.consensus import error_aware_consensus
from src.nacc.feature_opt import optimize_features
from src.nacc.perturbations import PERTURBATION_TYPES, apply_perturbation
from src.nacc.reliability import compute_cluster_reliability_fingerprint
from src.nacc.stability import compute_sample_stability
from src.nacc.validation import validate_clustering


def test_perturbations_all_types():
    X = np.random.default_rng(0).normal(size=(40, 20))
    for ptype in PERTURBATION_TYPES:
        Xp, mask, meta = apply_perturbation(X, ptype, level=0.5, seed=7)
        assert Xp.shape == X.shape
        assert mask.shape == (40,)
        assert mask.dtype == bool
        assert meta["type"] == ptype
        if ptype == "sample_resampling":
            assert mask.sum() < 40
        else:
            assert mask.all()


def test_divi_gates_and_base_partitions():
    X, y, _ = generate_synth_sparse_highdim(seed=1, n_samples=60, n_features=80, n_informative=10, n_classes=3)
    gates = compute_divi_feature_gates(X)
    assert gates.shape == (80,)
    assert np.all((gates >= 0.05) & (gates <= 1.0))

    parts = generate_noise_aware_base_partitions(X, n_clusters=3, n_partitions=8, seed=42)
    assert len(parts) == 8
    for p in parts:
        assert p["labels"].shape == (60,)
        assert p["present_mask"].shape == (60,)
        assert np.all(p["labels"][p["present_mask"]] >= 0)


@pytest.mark.parametrize("mode", ["hybrid", "ga", "pso", "filter"])
def test_feature_optimization_modes(mode):
    X, _, _ = generate_synth_sparse_highdim(seed=2, n_samples=48, n_features=30, n_informative=8, n_classes=3)
    w, info = optimize_features(X, n_clusters=3, mode=mode, seed=11, pop_size=6, n_iters=4)
    assert w.shape == (30,)
    assert np.all((w >= 0.0) & (w <= 1.0))
    assert info["mode"] == mode


def test_stability_and_consensus_with_masks():
    X, _, _ = generate_synth_hetero_reliability(seed=5, n_samples=45, n_features=50)
    parts = generate_noise_aware_base_partitions(X, n_clusters=3, n_partitions=12, seed=5, subsample_rate=0.8)
    stab = compute_sample_stability(parts, n_clusters=3, seed=5)
    assert stab["stability_scores"].shape == (45,)
    assert set(stab["group_counts"].keys()) == {"Core", "Halo", "Uncertain"}
    assert sum(stab["group_counts"].values()) == 45

    cons = error_aware_consensus(X, parts, stab, n_clusters=3, seed=5)
    assert cons["labels"].shape == (45,)
    assert cons["H_pos"].shape == (45, 45)
    assert cons["D_H"].shape == (45, 45)
    assert np.isclose(cons["partition_weights"].sum(), 1.0, atol=1e-6)


@pytest.mark.parametrize("variant", ["V1", "V2", "V3", "V4", "V5", "V6"])
def test_nacc_all_six_ablation_variants(variant):
    X, y, _ = generate_synth_hetero_reliability(seed=10, n_samples=60, n_features=50)
    model = NACC(variant=variant, n_partitions=8, pop_size=6, n_iters=3, compute_fingerprint=(variant == "V6"), fingerprint_levels=(0.3,))
    model.fit(X, n_clusters=3, seed=42)
    labels = model.predict_labels()
    rel = model.get_reliability()
    assert labels.shape == (60,)
    assert len(np.unique(labels)) >= 2
    assert "stability_scores" in rel
    if variant == "V6":
        assert "reliability_fingerprint" in rel
        fp = rel["reliability_fingerprint"]
        assert len(fp["cluster_fingerprints"]) >= 2


def test_validation_and_reliability_modules():
    X, y, _ = generate_synth_sparse_highdim(seed=3, n_samples=60, n_features=30, n_informative=10, n_classes=3)
    model = NACC(variant="V6", n_partitions=8, pop_size=6, n_iters=3).fit(X, n_clusters=3, seed=42)
    labels = model.predict_labels()
    rel = model.get_reliability()
    val = validate_clustering(X, labels, y_true=y, feature_weights=rel["feature_weights"], run_downstream=True, seed=42)
    assert "silhouette" in val["internal"]
    assert "dunn" in val["internal"]
    assert "ari" in val["external"]
    assert "weighted_features_knn" in val["downstream"]
    assert "cluster_augmented_rf" in val["downstream"]
    assert "cluster_augmented_svm" in val["downstream"]

    fp = compute_cluster_reliability_fingerprint(
        X, labels, n_clusters=3,
        fit_predict_fn=lambda Xp, kc, sd: {"labels": NACC(variant="V2", n_partitions=6).fit(Xp, kc, sd).predict_labels()},
        levels=(0.2, 0.5),
        seed=42,
    )
    assert "additive_noise" in fp["curves"]
    assert "batch_effect" in fp["curves"]
