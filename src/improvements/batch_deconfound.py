"""Gap G5: Unsupervised batch-deconfounded NACC without technical batch labels."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score

from src.base import ClusteringMethod
from src.improvements.pareto_feature_opt import compute_winsor_bc_gates
from src.nacc.pipeline import NACC
from src.utils import sanitize_input


def detect_and_deflate_batch_factor(
    X: np.ndarray,
    n_clusters: int,
    seed: int = 42,
    var_ratio_thresh: float = 2.0,
    pr_thresh: float = 0.50,
    ch_gain_thresh: float = 1.25,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Detect and suppress dominant dense rank-1 batch nuisance unsupervisedly.

    Triggers PC1 deflation only when:
      1) PC1/PC2 variance ratio >= ``var_ratio_thresh``
      2) Loading participation ratio >= ``pr_thresh`` (global nuisance, not sparse feature)
      3) Removing PC1 strictly improves multimodal separation (CH & Silhouette) on
         top-WinsorBC features.
    """
    X_clean = sanitize_input(X)
    n, p = X_clean.shape
    k = min(max(2, n_clusters), n)
    if n < k + 2 or p < 4:
        return X_clean, {"batch_deflated": False, "pc1_pc2_ratio": 1.0, "pr1": 0.0}

    X_c = X_clean - X_clean.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
    if len(S) < 2:
        return X_clean, {"batch_deflated": False, "pc1_pc2_ratio": 1.0, "pr1": 0.0}

    v1, v2 = float(S[0] ** 2), float(S[1] ** 2)
    ratio = v1 / max(v2, 1e-12)
    abs_load = np.abs(Vt[0])
    pr1 = float((abs_load.sum() ** 2) / (len(abs_load) * np.sum(abs_load ** 2) + 1e-12))

    if ratio < var_ratio_thresh or pr1 < pr_thresh:
        return X_clean, {"batch_deflated": False, "pc1_pc2_ratio": ratio, "pr1": pr1}

    X_def1 = X_c - np.outer(U[:, 0] * S[0], Vt[0])

    def _bc_sep(Xm: np.ndarray) -> Tuple[float, float]:
        bc = compute_winsor_bc_gates(Xm)
        top_m = min(max(k * 5, 25), Xm.shape[1])
        idx = np.argsort(bc)[::-1][:top_m]
        Xs = Xm[:, idx]
        lbl = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(Xs)
        if len(np.unique(lbl)) < 2:
            return 0.0, 0.0
        return float(silhouette_score(Xs, lbl)), float(calinski_harabasz_score(Xs, lbl))

    sil_raw, ch_raw = _bc_sep(X_clean)
    sil_def, ch_def = _bc_sep(X_def1)

    triggered = (ch_def >= ch_gain_thresh * max(ch_raw, 1e-6)) and (sil_def >= sil_raw + 0.03)
    X_out = X_def1 if triggered else X_clean
    return X_out, {
        "batch_deflated": bool(triggered),
        "pc1_pc2_ratio": float(ratio),
        "pr1": float(pr1),
        "sil_raw": sil_raw,
        "sil_def": sil_def,
        "ch_raw": ch_raw,
        "ch_def": ch_def,
    }


class NACC_G5_BatchDeconfound(ClusteringMethod):
    """NACC augmented with unsupervised rank-1 batch confounder detection & deflation."""

    name = "NACC_G5_BatchDeconfound"

    def __init__(
        self,
        n_partitions: int = 24,
        pop_size: int = 8,
        n_iters: int = 6,
        alpha_dissim: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            pop_size=pop_size,
            n_iters=n_iters,
            alpha_dissim=alpha_dissim,
            **kwargs,
        )
        self.n_partitions = n_partitions
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.alpha_dissim = alpha_dissim

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC_G5_BatchDeconfound":
        t0 = time.perf_counter()
        X_use, batch_info = detect_and_deflate_batch_factor(X, n_clusters=n_clusters, seed=seed)
        inner = NACC(
            variant="V6",
            opt_mode="hybrid",
            n_partitions=self.n_partitions,
            pop_size=self.pop_size,
            n_iters=self.n_iters,
            alpha_dissim=self.alpha_dissim,
        ).fit(X_use, n_clusters=n_clusters, seed=seed)

        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.labels_ = inner.predict_labels()
        rel = dict(inner.get_reliability())
        rel["batch_deconfound"] = batch_info
        rel["runtime_sec"] = self.runtime_sec_
        self.reliability_ = rel
        return self
