"""Unit and integration tests for Master Prompt 2 extensions (Part B NACC_Auto & Part C C1-C4)."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from data.synthetic import (
    generate_synth_batch_shift,
    generate_synth_hetero_reliability,
    generate_synth_sparse_highdim,
)
from src.extensions_v2 import (
    NACC_Auto,
    NACC_C1_MultiBatch,
    NACC_C4_BCaFP,
    NACC_EstK,
    NACC_Scalable,
    detect_and_deflate_multifactor_batch,
    diagnose_data_regime,
    estimate_k_eigengap,
    estimate_k_gap,
    estimate_k_nacc,
    estimate_k_pac,
    estimate_k_silhouette,
    scalable_error_aware_consensus,
)
from src.nacc.base_clustering import generate_noise_aware_base_partitions
from src.nacc.perturbations import apply_perturbation


def test_part_b_nacc_auto_regime_selector():
    # 1. Sparse high-D should trigger G6
    Xs_raw, _, _ = generate_synth_sparse_highdim(seed=42, n_samples=120, n_features=300, n_informative=20, n_classes=4)
    Xs = StandardScaler().fit_transform(Xs_raw)
    _, diag_s = diagnose_data_regime(Xs, n_clusters=4, seed=42)
    assert diag_s["use_g6"] is True
    assert diag_s["use_g4"] is False

    # 2. Batch shift should trigger G5
    Xb_raw, _, _ = generate_synth_batch_shift(seed=43, n_samples=180, n_features=300, n_informative=30, n_classes=3)
    Xb = StandardScaler().fit_transform(Xb_raw)
    _, diag_b = diagnose_data_regime(Xb, n_clusters=3, seed=42)
    assert diag_b["use_g5"] is True

    # 3. Outliers stress should trigger G4
    Xh_raw, _, _ = generate_synth_hetero_reliability(seed=44, n_samples=90, n_features=60)
    Xh = StandardScaler().fit_transform(Xh_raw)
    Xo, _, _ = apply_perturbation(Xh, "outliers", level=0.50, seed=7)
    m_auto = NACC_Auto(n_partitions=8, pop_size=4, n_iters=2).fit(Xo, n_clusters=3, seed=42)
    assert m_auto.predict_labels().shape == (90,)
    assert m_auto.get_reliability()["regime_diagnosis"]["use_g4"] is True


def test_c1_multifactor_batch_deflation():
    rng = np.random.default_rng(11)
    n, p = 120, 100
    y_bio = np.repeat(np.arange(3), n // 3)
    X_bio = np.zeros((n, p))
    for c in range(3):
        X_bio[y_bio == c, :20] = (c - 1) * 2.2
    X_bio += rng.normal(0.0, 0.7, size=(n, p))
    # Inject 2 orthogonal global batch factors (4 batches) with equal strength
    b1 = rng.choice([-1.0, 1.0], size=(n, 1))
    b2 = rng.choice([-1.0, 1.0], size=(n, 1))
    v1 = rng.normal(0.0, 2.5, size=(1, p))
    v2 = rng.normal(0.0, 2.4, size=(1, p))
    X_mb = StandardScaler().fit_transform(X_bio + b1 @ v1 + b2 @ v2)

    X_def, info = detect_and_deflate_multifactor_batch(X_mb, n_clusters=3, seed=42)
    assert X_def.shape == X_mb.shape
    assert info["n_factors_deflated"] >= 1

    model = NACC_C1_MultiBatch(n_partitions=8, pop_size=4, n_iters=2).fit(X_mb, n_clusters=3, seed=42)
    assert model.predict_labels().shape == (n,)
    assert len(np.unique(model.predict_labels())) >= 2


def test_c2_k_estimation_methods():
    rng = np.random.default_rng(7)
    X = np.vstack([
        rng.normal([0, 0, 0, 0], 0.35, size=(25, 4)),
        rng.normal([4, 4, 0, 0], 0.35, size=(25, 4)),
        rng.normal([0, 4, 4, 0], 0.35, size=(25, 4)),
    ])
    X = StandardScaler().fit_transform(X)

    k_sil, _ = estimate_k_silhouette(X, k_min=2, k_max=6, seed=42)
    k_gap, _ = estimate_k_gap(X, k_min=2, k_max=6, n_refs=10, seed=42)
    k_pac, _ = estimate_k_pac(X, k_min=2, k_max=6, n_partitions=10, seed=42)
    k_eig, _ = estimate_k_eigengap(X, k_min=2, k_max=6, n_partitions=10, seed=42)
    k_nacc, _ = estimate_k_nacc(X, k_min=2, k_max=6, n_partitions=10, seed=42)

    assert k_sil == 3
    assert k_gap == 3
    assert k_pac == 3
    assert k_eig == 3
    assert k_nacc == 3

    m = NACC_EstK(k_min=2, k_max=5, n_partitions=8, pop_size=4, n_iters=2).fit(X, seed=42)
    assert m.predict_labels().shape == (75,)
    assert m.get_reliability()["estimated_k"] == 3


def test_c3_scalable_consensus_integration():
    rng = np.random.default_rng(21)
    X = np.vstack([
        rng.normal(0.0, 0.5, size=(60, 20)),
        rng.normal(3.0, 0.5, size=(60, 20)),
        rng.normal(-3.0, 0.5, size=(60, 20)),
    ])
    X = StandardScaler().fit_transform(X)
    parts = generate_noise_aware_base_partitions(X, n_clusters=3, n_partitions=10, seed=42)
    cons = scalable_error_aware_consensus(X, parts, n_clusters=3, n_anchors=36, seed=42)
    assert cons["labels"].shape == (180,)
    assert cons["stability_scores"].shape == (180,)
    assert np.isclose(cons["partition_weights"].sum(), 1.0, atol=1e-6)
    assert set(cons["group_counts"].keys()) == {"Core", "Halo", "Uncertain"}

    m = NACC_Scalable(n_partitions=8, pop_size=4, n_iters=2, use_feature_opt=False).fit(X, n_clusters=3, seed=42)
    assert m.predict_labels().shape == (180,)
    assert len(np.unique(m.predict_labels())) == 3


def test_c4_refit_bca_bootstrap_fingerprint():
    X_raw, _, _ = generate_synth_hetero_reliability(seed=44, n_samples=48, n_features=20, n_informative=12)
    X = StandardScaler().fit_transform(X_raw)
    m = NACC_C4_BCaFP(
        n_partitions=6,
        pop_size=4,
        n_iters=2,
        n_bootstrap=12,
        fingerprint_levels=(0.3,),
    ).fit(X, n_clusters=3, seed=42)
    rel = m.get_reliability()
    bfp = rel["bca_bootstrap_fingerprint"]
    assert bfp["n_bootstrap"] == 12
    assert len(bfp["cluster_overall_ci"]) >= 2
    for v in bfp["cluster_overall_ci"].values():
        assert 0.0 <= v["bca_ci95_low"] <= v["bca_ci95_high"] <= 1.0
