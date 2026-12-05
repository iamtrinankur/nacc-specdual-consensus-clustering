"""Unit tests & published-behavior sanity checks for all 9 Phase 1 baselines."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs, make_circles
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from src.newalgo.baselines_v3 import V3_BASELINE_NAMES, build_v3_baselines


def test_all_nine_baselines_api_and_oracle_blobs() -> None:
    X, y = make_blobs(n_samples=120, n_features=30, centers=3, cluster_std=0.6, random_state=42)
    X = StandardScaler().fit_transform(X)
    models = build_v3_baselines()
    assert list(models.keys()) == V3_BASELINE_NAMES
    assert len(models) == 9

    for name, m in models.items():
        m.fit(X, n_clusters=3, seed=42)
        lbl = m.predict_labels()
        assert lbl.shape == (120,)
        assert np.issubdtype(lbl.dtype, np.integer)
        assert (lbl >= 0).all(), f"{name} returned negative label"
        rel = m.get_reliability()
        assert "runtime_sec" in rel
        ari = adjusted_rand_score(y, lbl)
        if name != "hdbscan":
            assert ari >= 0.85, f"{name} failed clean isotropic blob sanity (ARI={ari:.3f})"
        else:
            assert ari >= 0.50, f"hdbscan failed clean blob sanity (ARI={ari:.3f})"


def test_all_nine_baselines_estimated_k_and_determinism() -> None:
    X, _ = make_blobs(n_samples=90, n_features=16, centers=3, cluster_std=0.55, random_state=7)
    X = StandardScaler().fit_transform(X)

    m1 = build_v3_baselines()
    m2 = build_v3_baselines()
    for name in V3_BASELINE_NAMES:
        l1 = m1[name].fit(X, n_clusters=None, seed=42).predict_labels()
        l2 = m2[name].fit(X, n_clusters=None, seed=42).predict_labels()
        assert l1.shape == (90,)
        assert (l1 >= 0).all()
        assert np.array_equal(l1, l2), f"{name} is not deterministic with fixed seed"


def test_published_behaviors_spectral_sc3_cohirf_hdbscan() -> None:
    # 1. Spectral handles non-convex concentric manifolds better than KMeans
    Xm, ym = make_circles(n_samples=180, factor=0.45, noise=0.05, random_state=42)
    Xm = StandardScaler().fit_transform(Xm)
    models = build_v3_baselines()
    ari_spec = adjusted_rand_score(ym, models["spectral"].fit(Xm, n_clusters=2, seed=42).predict_labels())
    ari_km = adjusted_rand_score(ym, models["kmeans"].fit(Xm, n_clusters=2, seed=42).predict_labels())
    assert ari_spec > ari_km + 0.50

    # 2. SC3 bulk and CoHiRF expose multi-view / hierarchical consensus metadata
    Xb, yb = make_blobs(n_samples=90, n_features=60, centers=3, cluster_std=0.6, random_state=11)
    Xb = StandardScaler().fit_transform(Xb)
    sc3_rel = models["sc3_bulk"].fit(Xb, n_clusters=3, seed=11).get_reliability()
    coh_rel = models["cohirf"].fit(Xb, n_clusters=3, seed=11).get_reliability()
    assert sc3_rel["n_base_views"] >= 12
    assert "n_levels" in coh_rel and coh_rel["n_final_reps"] <= 90

    # 3. HDBSCAN detects & logs noise points while assigning no -1 externally
    Xb3, _ = make_blobs(n_samples=90, n_features=8, centers=3, cluster_std=0.4, random_state=11)
    rng = np.random.default_rng(11)
    Xo = np.vstack([Xb3, rng.uniform(-8.0, 8.0, size=(12, 8))])
    Xo = StandardScaler().fit_transform(Xo)
    hd = models["hdbscan"].fit(Xo, n_clusters=3, seed=11)
    lbl_hd = hd.predict_labels()
    rel_hd = hd.get_reliability()
    assert rel_hd["noise_frac"] > 0.0
    assert (lbl_hd >= 0).all()

    # 4. Edge case: p >> n with constant features and NaNs across all 9 baselines
    Xe = rng.normal(0.0, 1.0, size=(36, 200))
    Xe[:, :10] = 5.0  # constant columns
    Xe[0, 15] = np.nan
    for name, m in build_v3_baselines().items():
        lbl = m.fit(Xe, n_clusters=3, seed=42).predict_labels()
        assert lbl.shape == (36,)
        assert np.isfinite(lbl).all()
