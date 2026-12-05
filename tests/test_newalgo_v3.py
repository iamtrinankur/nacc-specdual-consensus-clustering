"""Unit tests for SpecDual-EC and its ablation suite."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_circles
from sklearn.metrics import adjusted_rand_score

from src.newalgo.specdual_ec import (
    SpecDualEC,
    V3_NEWALGO_NAMES,
    _euclidean_distance,
    _self_tuning_knn_laplacian,
    build_v3_newalgo_suite,
)


def test_specdual_api_determinism_and_estk():
    X, y = make_blobs(n_samples=120, n_features=40, centers=3, cluster_std=0.8, random_state=7)
    suite = build_v3_newalgo_suite()
    assert set(suite.keys()) == set(V3_NEWALGO_NAMES)

    for name, model in suite.items():
        # Oracle K + determinism
        lbl1 = model.fit(X, n_clusters=3, seed=42).predict_labels()
        lbl2 = model.fit(X, n_clusters=3, seed=42).predict_labels()
        assert lbl1.shape == (120,)
        assert np.array_equal(lbl1, lbl2), f"{name} is not seed-deterministic"
        assert adjusted_rand_score(y, lbl1) >= 0.90, f"{name} failed clean blobs"

        rel = model.get_reliability()
        assert "consensus_matrix" in rel
        assert rel["consensus_matrix"].shape == (120, 120)
        assert np.isclose(np.sum(rel["partition_weights"]), 1.0, atol=1e-5)

        # Estimated K (label-free)
        lbl_e = model.fit(X, n_clusters=None, seed=42).predict_labels()
        assert lbl_e.shape == (120,)
        assert len(np.unique(lbl_e)) >= 2
        assert adjusted_rand_score(y, lbl_e) >= 0.85, f"{name} failed est-K blobs"


def test_specdual_edge_cases_and_noise_regimes():
    rng = np.random.default_rng(123)
    # 1. p >> n, constant columns, NaNs, Infs
    X_pdn = rng.normal(0.0, 1.0, size=(34, 240))
    X_pdn[:12, :15] += 2.5
    X_pdn[12:24, 15:30] += 2.5
    X_pdn[:, 50:60] = 3.14
    X_pdn[0, 5] = np.nan
    X_pdn[4, 9] = np.inf
    m = SpecDualEC()
    lbl = m.fit(X_pdn, n_clusters=3, seed=42).predict_labels()
    assert lbl.shape == (34,)
    assert np.all(np.isfinite(lbl)) and np.min(lbl) >= 0

    # 2. Sparse high-D + Student-t outliers (tests feature screening & rank correlation)
    y_true = np.repeat(np.arange(3), 40)
    X_sp = rng.standard_t(df=2.2, size=(120, 350)) * 0.6
    for c in range(3):
        X_sp[y_true == c, c * 8 : (c + 1) * 8] += 3.5
    lbl_sp = SpecDualEC().fit(X_sp, n_clusters=3, seed=42).predict_labels()
    assert adjusted_rand_score(y_true, lbl_sp) >= 0.80

    # 3. Concentric nonlinear circles (verifies self-tuning KNN Laplacian component)
    X_cir, y_cir = make_circles(n_samples=160, factor=0.45, noise=0.05, random_state=42)
    vecs_c, _ = _self_tuning_knn_laplacian(_euclidean_distance(X_cir))
    lbl_cir = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(vecs_c[:, :2])
    assert adjusted_rand_score(y_cir, lbl_cir) >= 0.90

    # 4. Imbalanced sparse high-D + multiplicative sample-norm scaling distortion
    y_imb = np.array([0] * 60 + [1] * 25 + [2] * 12)
    X_imb = rng.normal(0.0, 0.7, size=(len(y_imb), 300))
    for c in range(3):
        X_imb[y_imb == c, c * 15 : (c + 1) * 15] += 2.2
    scales = rng.uniform(0.4, 2.5, size=(len(y_imb), 1))
    X_imb = X_imb * scales
    lbl_imb = SpecDualEC().fit(X_imb, n_clusters=3, seed=42).predict_labels()
    assert adjusted_rand_score(y_imb, lbl_imb) >= 0.75

    # 5. Tiny samples (n=2) graceful fallback
    lbl_tiny = SpecDualEC().fit(rng.normal(size=(2, 10)), n_clusters=2, seed=42).predict_labels()
    assert lbl_tiny.shape == (2,)
