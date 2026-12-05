"""Gap G4 + G9: Adaptive perturbation-calibrated Core/Halo & multivariate outlier-shielded NACC."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple
import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.base import ClusteringMethod
from src.nacc.pipeline import NACC
from src.utils import sanitize_input


def detect_multivariate_outliers_knn(
    X: np.ndarray,
    n_clusters: int,
    z_thresh: float = 3.0,
    min_inlier_frac: float = 0.72,
) -> Tuple[np.ndarray, np.ndarray]:
    """Identify gross multivariate outliers via robust MAD z-score of k-NN median distance."""
    n = X.shape[0]
    k_nn = max(4, min(12, n // max(2 * n_clusters, 2)))
    if n <= k_nn + 1:
        return np.ones(n, dtype=bool), np.zeros(n, dtype=np.float64)

    nbrs = NearestNeighbors(n_neighbors=k_nn + 1).fit(X)
    dists, _ = nbrs.kneighbors(X)
    knn_med = np.median(dists[:, 1:], axis=1)
    med = float(np.median(knn_med))
    mad = float(np.median(np.abs(knn_med - med))) + 1e-8
    z_out = (knn_med - med) / (1.4826 * mad)

    inlier_mask = z_out <= z_thresh
    min_keep = min(n, max(n_clusters * 3, int(np.ceil(min_inlier_frac * n))))
    if int(np.sum(inlier_mask)) < min_keep:
        keep_idx = np.argsort(z_out)[:min_keep]
        inlier_mask = np.zeros(n, dtype=bool)
        inlier_mask[keep_idx] = True

    return inlier_mask, z_out


def calibrate_core_halo_thresholds(scores: np.ndarray) -> Tuple[float, float]:
    """Calibrate Core/Halo thresholds adaptively from ensemble stability distribution."""
    q25, q70 = np.quantile(scores, [0.25, 0.70])
    sd = float(np.std(scores))
    core_t = float(np.clip(q70 - 0.10 * sd, 0.58, 0.85))
    halo_t = float(np.clip(q25 + 0.05 * sd, 0.35, core_t - 0.10))
    return core_t, halo_t


class NACC_G4_AdaptiveOutlier(ClusteringMethod):
    """NACC with multivariate k-NN outlier shielding and quantile-calibrated Core/Halo."""

    name = "NACC_G4_AdaptiveOutlier"

    def __init__(
        self,
        n_partitions: int = 24,
        pop_size: int = 8,
        n_iters: int = 6,
        alpha_dissim: float = 0.5,
        z_thresh: float = 3.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            pop_size=pop_size,
            n_iters=n_iters,
            alpha_dissim=alpha_dissim,
            z_thresh=z_thresh,
            **kwargs,
        )
        self.n_partitions = n_partitions
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.alpha_dissim = alpha_dissim
        self.z_thresh = z_thresh

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC_G4_AdaptiveOutlier":
        t0 = time.perf_counter()
        X_clean = sanitize_input(X)
        n, p = X_clean.shape
        k = min(max(2, n_clusters), n)

        inliers, z_out = detect_multivariate_outliers_knn(X_clean, n_clusters=k, z_thresh=self.z_thresh)
        n_shielded = int(n - np.sum(inliers))

        if n_shielded > 0:
            inner = NACC(
                variant="V6",
                opt_mode="hybrid",
                n_partitions=self.n_partitions,
                pop_size=self.pop_size,
                n_iters=self.n_iters,
                alpha_dissim=self.alpha_dissim,
            ).fit(X_clean[inliers], n_clusters=k, seed=seed)

            in_labels = inner.predict_labels()
            rel_in = inner.get_reliability()
            fw = rel_in["feature_weights"]
            Xw_in = X_clean[inliers] * fw[None, :]
            Xw_all = X_clean * fw[None, :]

            active_c = np.unique(in_labels)
            centers = np.vstack([Xw_in[in_labels == c].mean(axis=0) for c in active_c])
            out_idx = np.where(~inliers)[0]
            dists = np.linalg.norm(Xw_all[out_idx, None, :] - centers[None, :, :], axis=2)

            labels_full = np.zeros(n, dtype=int)
            labels_full[inliers] = in_labels
            labels_full[out_idx] = active_c[np.argmin(dists, axis=1)]

            stab_full = np.zeros(n, dtype=np.float64)
            stab_full[inliers] = rel_in["stability_scores"]
            # Discount outlier stability inversely with z-score excess
            stab_full[out_idx] = np.clip(0.5 * np.exp(-0.3 * np.maximum(z_out[out_idx] - self.z_thresh, 0.0)), 0.05, 0.49)
        else:
            inner = NACC(
                variant="V6",
                opt_mode="hybrid",
                n_partitions=self.n_partitions,
                pop_size=self.pop_size,
                n_iters=self.n_iters,
                alpha_dissim=self.alpha_dissim,
            ).fit(X_clean, n_clusters=k, seed=seed)
            labels_full = inner.predict_labels()
            rel_in = inner.get_reliability()
            fw = rel_in["feature_weights"]
            stab_full = rel_in["stability_scores"]

        core_t, halo_t = calibrate_core_halo_thresholds(stab_full)
        groups = np.where(stab_full >= core_t, "Core", np.where(stab_full >= halo_t, "Halo", "Uncertain"))
        c_cnt = int(np.sum(groups == "Core"))
        h_cnt = int(np.sum(groups == "Halo"))
        u_cnt = int(np.sum(groups == "Uncertain"))

        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.labels_ = labels_full
        self.reliability_ = {
            "feature_weights": fw,
            "stability_scores": stab_full,
            "groups": groups,
            "group_counts": {"Core": c_cnt, "Halo": h_cnt, "Uncertain": u_cnt},
            "group_proportions": {
                "Core": float(c_cnt / n),
                "Halo": float(h_cnt / n),
                "Uncertain": float(u_cnt / n),
            },
            "adaptive_core_thresh": core_t,
            "adaptive_halo_thresh": halo_t,
            "outlier_shielded_count": n_shielded,
            "confounding_risk_flag": bool(n_shielded >= max(3, int(0.08 * n))),
            "consensus_sharpness": rel_in.get("consensus_sharpness", np.nan),
            "runtime_sec": self.runtime_sec_,
        }
        return self
