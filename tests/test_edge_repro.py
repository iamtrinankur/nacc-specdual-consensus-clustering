"""Edge-case and bit-for-bit reproducibility tests."""

import numpy as np

from src.baselines import GMM3WDCEBaseline, SDGCABaseline
from src.nacc import NACC
from src.nacc.validation import validate_clustering
from src.utils import compute_internal_metrics


def test_reproducibility_fixed_seed():
    X = np.random.default_rng(100).normal(size=(48, 25))
    m1 = NACC(variant="V6", n_partitions=8, pop_size=6, n_iters=3).fit(X, n_clusters=3, seed=123)
    m2 = NACC(variant="V6", n_partitions=8, pop_size=6, n_iters=3).fit(X, n_clusters=3, seed=123)
    assert np.array_equal(m1.predict_labels(), m2.predict_labels())
    assert np.allclose(m1.get_reliability()["feature_weights"], m2.get_reliability()["feature_weights"])
    assert np.allclose(m1.get_reliability()["stability_scores"], m2.get_reliability()["stability_scores"])


def test_edge_case_tiny_clusters_and_p_much_greater_than_n():
    rng = np.random.default_rng(99)
    # 18 samples (3 clusters of size 3, 6, 9) and 300 features (p >> n)
    X = rng.normal(size=(18, 300))
    X[:3, :20] += 3.0
    X[3:9, 20:40] -= 3.0
    m = NACC(variant="V6", n_partitions=8, pop_size=6, n_iters=3).fit(X, n_clusters=3, seed=42)
    labels = m.predict_labels()
    assert labels.shape == (18,)
    assert len(np.unique(labels)) >= 2


def test_edge_case_constant_features_and_missing_values():
    rng = np.random.default_rng(77)
    X = rng.normal(size=(40, 20))
    X[:, 0] = 5.0  # constant non-zero feature
    X[:, 1] = 0.0  # all-zero feature
    X[3, 4] = np.nan
    X[10, 7] = np.inf

    for model in [
        NACC(variant="V6", n_partitions=8, pop_size=6, n_iters=3),
        SDGCABaseline(n_partitions=8),
        GMM3WDCEBaseline(n_partitions=8),
    ]:
        model.fit(X, n_clusters=2, seed=42)
        labels = model.predict_labels()
        assert labels.shape == (40,)
        assert np.all(np.isfinite(labels))


def test_edge_case_label_noise_and_degenerate_metrics():
    rng = np.random.default_rng(55)
    X = rng.normal(size=(36, 15))
    y_noisy = rng.integers(0, 3, size=36)
    m = NACC(variant="V6", n_partitions=6, pop_size=6, n_iters=3).fit(X, n_clusters=3, seed=42)
    val = validate_clustering(X, m.predict_labels(), y_true=y_noisy, run_downstream=True, seed=42)
    assert np.isfinite(val["external"]["ari"])
    assert np.isfinite(val["downstream"]["weighted_features_knn"]["accuracy"])

    # Degenerate single-cluster labels should not crash internal metrics
    single = np.zeros(36, dtype=int)
    mets = compute_internal_metrics(X, single)
    assert mets["silhouette"] == 0.0
    assert mets["dunn"] == 0.0
