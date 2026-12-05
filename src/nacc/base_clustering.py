"""Noise-aware base clustering via random projections, DIVI-style feature gating, and perturbations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

from src.utils import sanitize_input


def compute_divi_feature_gates(X: np.ndarray, present_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute DIVI-style continuous feature gates in [0.05, 1.0] attenuating noisy features.

    Inspired by Chen (2026, DIVI arXiv:2604.06864): prioritizes features with higher
    multi-modal spread / inter-quartile contrast relative to median absolute deviation,
    applying smooth sigmoid gating.
    """
    X_sub = X[present_mask] if present_mask is not None else X
    med = np.median(X_sub, axis=0)
    mad = np.median(np.abs(X_sub - med), axis=0) + 1e-6
    q90 = np.percentile(X_sub, 90, axis=0)
    q10 = np.percentile(X_sub, 10, axis=0)
    # Multi-modal tail-to-core contrast ratio
    contrast = (q90 - q10) / mad
    # Standardize across features and squash via sigmoid
    c_std = np.std(contrast)
    z = (contrast - np.median(contrast)) / (c_std + 1e-6)
    gates = 1.0 / (1.0 + np.exp(-np.clip(z, -6.0, 6.0)))
    return np.clip(gates, 0.05, 1.0)


def _cluster_view(
    X_view: np.ndarray,
    n_clusters: int,
    algo: str,
    seed: int,
) -> np.ndarray:
    n = X_view.shape[0]
    k = min(max(2, n_clusters), n)
    if algo == "kmeans":
        km = KMeans(n_clusters=k, n_init=5, max_iter=150, random_state=seed)
        return km.fit_predict(X_view).astype(int)
    if algo == "agglomerative":
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        return agg.fit_predict(X_view).astype(int)
    if algo == "gmm":
        d_eff = X_view.shape[1]
        X_use = X_view
        if d_eff > max(15, n // 2):
            # Lightweight orthogonal projection for GMM covariance stability when p >> n
            rng = np.random.default_rng(seed)
            proj = rng.normal(0.0, 1.0 / np.sqrt(min(20, d_eff)), size=(d_eff, min(20, d_eff)))
            X_use = X_view @ proj
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            reg_covar=1e-4,
            n_init=2,
            random_state=seed,
        )
        return gmm.fit_predict(X_use).astype(int)
    raise ValueError(f"Unknown base algorithm: {algo}")


def generate_noise_aware_base_partitions(
    X: np.ndarray,
    n_clusters: int,
    n_partitions: int = 24,
    seed: int = 42,
    feature_weights: Optional[np.ndarray] = None,
    subsample_rate: float = 0.85,
    noise_jitter: float = 0.08,
    dropout_rate: float = 0.15,
    base_algos: tuple[str, ...] = ("kmeans", "agglomerative", "gmm"),
) -> List[Dict[str, Any]]:
    """Generate diverse noise-aware base partitions over multiple views.

    Views cycle across:
      1) DIVI-style feature-gated + stochastic Bernoulli masked view
      2) Gaussian random projection view
      3) Controlled additive noise + subsampled view
      4) Combined gated + projected + jittered view
    """
    X_clean = sanitize_input(X)
    n, p = X_clean.shape
    rng = np.random.default_rng(seed)

    if feature_weights is not None:
        w = np.asarray(feature_weights, dtype=np.float64)
        X_weighted = X_clean * w[None, :]
    else:
        X_weighted = X_clean

    divi_gates = compute_divi_feature_gates(X_weighted)
    proj_dim = min(p, max(8, min(40, int(np.ceil(4.0 * np.log(max(n, 4)))))))

    partitions: List[Dict[str, Any]] = []
    view_modes = ("divi_gated", "random_proj", "noise_subsample", "hybrid_view")

    for m in range(n_partitions):
        sub_seed = int(rng.integers(0, 1_000_000_000))
        sub_rng = np.random.default_rng(sub_seed)
        v_mode = view_modes[m % len(view_modes)]
        algo = base_algos[m % len(base_algos)]

        # Subsample mask
        if subsample_rate < 1.0 and n > 12:
            n_sub = max(max(n_clusters + 1, 6), int(round(subsample_rate * n)))
            idx = np.sort(sub_rng.choice(n, size=min(n, n_sub), replace=False))
            present = np.zeros(n, dtype=bool)
            present[idx] = True
        else:
            idx = np.arange(n)
            present = np.ones(n, dtype=bool)

        X_sub = X_weighted[idx].copy()

        # Apply stochastic feature dropout
        feat_keep = sub_rng.random(p) >= dropout_rate
        if not np.any(feat_keep):
            feat_keep[sub_rng.integers(0, p)] = True

        if v_mode == "divi_gated":
            X_view = X_sub * (divi_gates[None, :] * feat_keep[None, :])
        elif v_mode == "random_proj":
            R = sub_rng.normal(0.0, 1.0 / np.sqrt(proj_dim), size=(p, proj_dim))
            X_view = X_sub @ R
        elif v_mode == "noise_subsample":
            X_view = X_sub + sub_rng.normal(0.0, noise_jitter, size=X_sub.shape)
            X_view = X_view * feat_keep[None, :]
        else:
            X_gated = X_sub * (divi_gates[None, :] * feat_keep[None, :])
            R = sub_rng.normal(0.0, 1.0 / np.sqrt(proj_dim), size=(p, proj_dim))
            X_view = X_gated @ R + sub_rng.normal(0.0, 0.5 * noise_jitter, size=(len(idx), proj_dim))

        sub_labels = _cluster_view(X_view, n_clusters=n_clusters, algo=algo, seed=sub_seed)
        full_labels = np.full(n, -1, dtype=int)
        full_labels[idx] = sub_labels

        partitions.append(
            {
                "labels": full_labels,
                "present_mask": present,
                "view_mode": v_mode,
                "algo": algo,
                "seed": sub_seed,
            }
        )

    return partitions
