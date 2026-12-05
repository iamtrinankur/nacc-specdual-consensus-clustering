"""Part B (Tasks B1-B2): Label-free regime selector and gated NACC_Auto pipeline."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.base import ClusteringMethod
from src.improvements.adaptive_outlier_consensus import (
    NACC_G4_AdaptiveOutlier,
    calibrate_core_halo_thresholds,
    detect_multivariate_outliers_knn,
)
from src.improvements.batch_deconfound import detect_and_deflate_batch_factor
from src.improvements.pareto_feature_opt import (
    NACC_G6_Pareto,
    compute_winsor_bc_gates,
)
from src.nacc.pipeline import NACC
from src.utils import sanitize_input


def diagnose_data_regime(
    X: np.ndarray,
    n_clusters: int,
    seed: int = 42,
    outlier_fz45_thresh: float = 0.040,
    outlier_q95_ratio_thresh: float = 2.35,
    outlier_fz6_thresh: float = 0.030,
    outlier_q975_ratio_thresh: float = 2.80,
    sparse_min_p: int = 250,
    sparse_sil_lift_thresh: float = 0.14,
    sparse_bc_hi_max_frac: float = 0.12,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Diagnose dataset regime strictly from unlabeled standardized features X.

    Decisions:
      1) Check G5 rank-1 global batch confounding via ``detect_and_deflate_batch_factor``.
      2) On the working matrix ``X_work``, compute k-NN distance tail statistics to
         detect gross multivariate outliers (G4+G9).
      3) Compute sparse multimodal subspace separation lift (top-WinsorBC vs full-space
         silhouette and high-BC feature fraction) to detect sparse high-D regimes (G6).
      4) Otherwise leave as clean dense baseline (``NACC_V6_hybrid``).
    """
    X_clean = sanitize_input(X)
    n, p = X_clean.shape
    k = min(max(2, n_clusters), n)

    # Step 1: Rank-1 global batch check (G5)
    X_work, batch_info = detect_and_deflate_batch_factor(X_clean, n_clusters=k, seed=seed)
    use_g5 = bool(batch_info.get("batch_deflated", False))

    # Step 2: Multivariate k-NN outlier tail diagnostics on X_work
    _, z_out = detect_multivariate_outliers_knn(X_work, n_clusters=k, z_thresh=3.0)
    k_nn = max(4, min(12, n // max(2 * k, 2)))
    if n > k_nn + 1:
        dists, _ = NearestNeighbors(n_neighbors=k_nn + 1).fit(X_work).kneighbors(X_work)
        knn_med = np.median(dists[:, 1:], axis=1)
        med = float(np.median(knn_med))
        q95_ratio = float(np.quantile(knn_med, 0.95) / max(med, 1e-8))
        q975_ratio = float(np.quantile(knn_med, 0.975) / max(med, 1e-8))
    else:
        q95_ratio, q975_ratio = 1.0, 1.0

    fz45 = float(np.mean(z_out > 4.5))
    fz6 = float(np.mean(z_out > 6.0))
    use_g4 = bool(
        (fz45 >= outlier_fz45_thresh and q95_ratio >= outlier_q95_ratio_thresh)
        or (fz6 >= outlier_fz6_thresh and q975_ratio >= outlier_q975_ratio_thresh)
    )

    # Step 3: Sparse high-D multimodal signal diagnostic on X_work
    w_bc = compute_winsor_bc_gates(X_work)
    frac_bc_hi = float(np.mean(w_bc > 0.75))
    top_m = min(35, p)
    idx_top = np.argsort(w_bc)[::-1][:top_m]

    sil_full, sil_top = 0.0, 0.0
    if n > k + 1 and not use_g4:
        lbl_full = KMeans(n_clusters=k, n_init=3, max_iter=50, random_state=seed).fit_predict(X_work)
        lbl_top = KMeans(n_clusters=k, n_init=3, max_iter=50, random_state=seed).fit_predict(X_work[:, idx_top])
        if len(np.unique(lbl_full)) >= 2:
            sil_full = float(silhouette_score(X_work, lbl_full))
        if len(np.unique(lbl_top)) >= 2:
            sil_top = float(silhouette_score(X_work[:, idx_top], lbl_top))
    sil_lift = float(sil_top - sil_full)

    use_g6 = bool(
        (not use_g4)
        and (p >= sparse_min_p)
        and (sil_lift >= sparse_sil_lift_thresh)
        and (frac_bc_hi <= sparse_bc_hi_max_frac)
    )

    if use_g4 and use_g5:
        regime = "G5+G4"
    elif use_g4:
        regime = "G4"
    elif use_g6 and use_g5:
        regime = "G5+G6"
    elif use_g6:
        regime = "G6"
    elif use_g5:
        regime = "G5"
    else:
        regime = "V6_default"

    diag = {
        "regime": regime,
        "use_g5": use_g5,
        "use_g4": use_g4,
        "use_g6": use_g6,
        "batch_info": batch_info,
        "fz45": fz45,
        "fz6": fz6,
        "q95_knn_ratio": q95_ratio,
        "q975_knn_ratio": q975_ratio,
        "frac_bc_hi": frac_bc_hi,
        "sil_full": sil_full,
        "sil_top50_bc": sil_top,
        "sil_lift_top50_bc": sil_lift,
    }
    return X_work, diag


class NACC_Auto(ClusteringMethod):
    """Label-free regime-gated NACC combining G5, G4+G9, G6, and clean V6_hybrid."""

    name = "NACC_Auto"

    def __init__(
        self,
        n_partitions: int = 24,
        pop_size: int = 8,
        n_iters: int = 6,
        alpha_dissim: float = 0.50,
        z_thresh: float = 3.0,
        outlier_fz45_thresh: float = 0.040,
        outlier_q95_ratio_thresh: float = 2.35,
        outlier_fz6_thresh: float = 0.030,
        outlier_q975_ratio_thresh: float = 2.80,
        sparse_min_p: int = 250,
        sparse_sil_lift_thresh: float = 0.14,
        sparse_bc_hi_max_frac: float = 0.12,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            pop_size=pop_size,
            n_iters=n_iters,
            alpha_dissim=alpha_dissim,
            z_thresh=z_thresh,
            outlier_fz45_thresh=outlier_fz45_thresh,
            outlier_q95_ratio_thresh=outlier_q95_ratio_thresh,
            outlier_fz6_thresh=outlier_fz6_thresh,
            outlier_q975_ratio_thresh=outlier_q975_ratio_thresh,
            sparse_min_p=sparse_min_p,
            sparse_sil_lift_thresh=sparse_sil_lift_thresh,
            sparse_bc_hi_max_frac=sparse_bc_hi_max_frac,
            **kwargs,
        )
        self.n_partitions = n_partitions
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.alpha_dissim = alpha_dissim
        self.z_thresh = z_thresh
        self.outlier_fz45_thresh = outlier_fz45_thresh
        self.outlier_q95_ratio_thresh = outlier_q95_ratio_thresh
        self.outlier_fz6_thresh = outlier_fz6_thresh
        self.outlier_q975_ratio_thresh = outlier_q975_ratio_thresh
        self.sparse_min_p = sparse_min_p
        self.sparse_sil_lift_thresh = sparse_sil_lift_thresh
        self.sparse_bc_hi_max_frac = sparse_bc_hi_max_frac

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC_Auto":
        t0 = time.perf_counter()
        X_clean = sanitize_input(X)
        k = min(max(2, n_clusters), X_clean.shape[0])

        X_work, diag = diagnose_data_regime(
            X_clean,
            n_clusters=k,
            seed=seed,
            outlier_fz45_thresh=self.outlier_fz45_thresh,
            outlier_q95_ratio_thresh=self.outlier_q95_ratio_thresh,
            outlier_fz6_thresh=self.outlier_fz6_thresh,
            outlier_q975_ratio_thresh=self.outlier_q975_ratio_thresh,
            sparse_min_p=self.sparse_min_p,
            sparse_sil_lift_thresh=self.sparse_sil_lift_thresh,
            sparse_bc_hi_max_frac=self.sparse_bc_hi_max_frac,
        )

        if diag["use_g4"]:
            inner: ClusteringMethod = NACC_G4_AdaptiveOutlier(
                n_partitions=self.n_partitions,
                pop_size=self.pop_size,
                n_iters=self.n_iters,
                alpha_dissim=self.alpha_dissim,
                z_thresh=self.z_thresh,
            ).fit(X_work, n_clusters=k, seed=seed)
        elif diag["use_g6"]:
            inner = NACC_G6_Pareto(
                n_partitions=self.n_partitions,
                alpha_dissim=self.alpha_dissim,
            ).fit(X_work, n_clusters=k, seed=seed)
        else:
            inner = NACC(
                variant="V6",
                opt_mode="hybrid",
                n_partitions=self.n_partitions,
                pop_size=self.pop_size,
                n_iters=self.n_iters,
                alpha_dissim=self.alpha_dissim,
            ).fit(X_work, n_clusters=k, seed=seed)

        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.labels_ = inner.predict_labels()
        rel = dict(inner.get_reliability())
        rel["regime_diagnosis"] = diag
        rel["batch_deconfound"] = diag["batch_info"]
        rel["runtime_sec"] = self.runtime_sec_
        self.reliability_ = rel
        return self
