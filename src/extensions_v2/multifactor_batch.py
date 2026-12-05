"""Part C1: Unsupervised multi-factor, block-structured, and nonlinear batch deconfounding."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, silhouette_score

from src.base import ClusteringMethod
from src.improvements.pareto_feature_opt import compute_winsor_bc_gates
from src.nacc.pipeline import NACC
from src.utils import sanitize_input


def _top_bc_separation(Xm: np.ndarray, n_clusters: int, seed: int) -> Tuple[float, float]:
    n, p = Xm.shape
    k = min(max(2, n_clusters), n - 1)
    bc = compute_winsor_bc_gates(Xm)
    top_m = min(max(k * 5, 25), p)
    idx = np.argsort(bc)[::-1][:top_m]
    Xs = Xm[:, idx]
    lbl = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(Xs)
    if len(np.unique(lbl)) < 2:
        return 0.0, 0.0
    return float(silhouette_score(Xs, lbl)), float(calinski_harabasz_score(Xs, lbl))


def _pseudo_batch_harmonize(
    X_svd: np.ndarray,
    nuis_scores: np.ndarray,
    n_clusters: int,
    seed: int,
) -> Tuple[np.ndarray, bool, int]:
    """Optional empirical scale/location harmonization across inferred pseudo-batches."""
    n, p = X_svd.shape
    if nuis_scores.shape[0] < 12:
        return X_svd, False, 0

    # Standardize nuisance coordinates before pseudo-batch discovery
    zn = (nuis_scores - nuis_scores.mean(axis=0)) / (nuis_scores.std(axis=0) + 1e-8)
    best_b, best_sil, best_lbl = 0, -1.0, None
    max_b = min(6, n // 6)
    for b in range(2, max_b + 1):
        lbl = KMeans(n_clusters=b, n_init=5, random_state=seed).fit_predict(zn)
        _, cnts = np.unique(lbl, return_counts=True)
        if int(cnts.min()) < max(4, int(0.08 * n)):
            continue
        sil = float(silhouette_score(zn, lbl))
        if sil > best_sil:
            best_sil = sil
            best_b = b
            best_lbl = lbl

    if best_lbl is None or best_sil < 0.42:
        return X_svd, False, 0

    # Robust location-scale alignment per inferred pseudo-batch (with shrinkage)
    glob_med = np.median(X_svd, axis=0)
    glob_mad = 1.4826 * np.median(np.abs(X_svd - glob_med), axis=0) + 1e-6
    X_harm = X_svd.copy()
    for b_id in np.unique(best_lbl):
        mask = best_lbl == b_id
        Xb = X_svd[mask]
        b_med = np.median(Xb, axis=0)
        b_mad = 1.4826 * np.median(np.abs(Xb - b_med), axis=0) + 1e-6
        # Shrink scale factor toward 1.0 proportionally to batch size to avoid noise amplification
        shrink = min(1.0, float(mask.sum()) / 20.0)
        scale = (1.0 - shrink) * 1.0 + shrink * np.clip(glob_mad / b_mad, 0.35, 3.0)
        X_harm[mask] = (Xb - b_med) * scale + glob_med

    sil_before, ch_before = _top_bc_separation(X_svd, n_clusters, seed)
    sil_after, ch_after = _top_bc_separation(X_harm, n_clusters, seed)
    if sil_after >= sil_before + 0.015 and ch_after >= 1.05 * max(ch_before, 1e-6):
        return X_harm, True, best_b
    return X_svd, False, 0


def detect_and_deflate_multifactor_batch(
    X: np.ndarray,
    n_clusters: int,
    seed: int = 42,
    max_factors: int = 5,
    subspace_gap_thresh: float = 1.95,
    pr_thresh: float = 0.60,
    ch_gain_thresh: float = 1.12,
    min_sil_after: float = 0.25,
    max_sil_drop: float = 0.04,
    enable_pseudobatch_scale: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Iteratively detect and deflate multi-factor dense batch nuisance subspaces.

    Unlike rank-1 G5 (which checks PC1/PC2 and fails when >=2 batch factors have similar
    eigenvalues), this evaluates dense prefix subspaces r = 1..max_factors where:
      1) All modes m < r have broad participation ratio PR_m >= pr_thresh (global nuisance)
      2) Spectral gap eig[r-1] / eig[r] >= subspace_gap_thresh separates batch subspace from biology
      3) Deflating modes 0..r-1 preserves/improves top-WinsorBC clustering (CH gain >= ch_gain_thresh
         and Silhouette >= max(min_sil_after, Sil_init - max_sil_drop)).
    """
    X_clean = sanitize_input(X)
    n, p = X_clean.shape
    k = min(max(2, n_clusters), n)
    if n < k + 3 or p < 6:
        return X_clean, {"n_factors_deflated": 0, "batch_deflated": False, "pseudobatch_harmonized": False}

    X_cur = X_clean - X_clean.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X_cur, full_matrices=False)
    eigvals = S ** 2
    if len(eigvals) < 3:
        return X_clean, {"n_factors_deflated": 0, "batch_deflated": False, "pseudobatch_harmonized": False}

    sil_cur, ch_cur = _top_bc_separation(X_cur, k, seed)
    sil_init, ch_init = sil_cur, ch_cur

    prs_checked: List[float] = []
    gaps_checked: List[float] = []
    limit = min(max_factors, len(eigvals) - 1)

    best_score = -np.inf
    best_sil = sil_init
    best_ch = ch_init
    best_X = X_cur
    deflated_indices: List[int] = []

    X_running = X_cur.copy()
    running_idx: List[int] = []
    all_dense = True

    for m in range(limit):
        abs_load = np.abs(Vt[m])
        pr = float((abs_load.sum() ** 2) / (len(abs_load) * np.sum(abs_load ** 2) + 1e-12))
        gap_next = float(eigvals[m] / max(eigvals[m + 1], 1e-12))
        prs_checked.append(pr)
        gaps_checked.append(gap_next)

        if pr < pr_thresh:
            all_dense = False
        if not all_dense:
            break

        X_running = X_running - np.outer(U[:, m] * S[m], Vt[m])
        running_idx.append(m)

        if gap_next >= subspace_gap_thresh:
            sil_c, ch_c = _top_bc_separation(X_running, k, seed)
            cond_gain = (ch_c >= ch_gain_thresh * max(ch_init, 1e-6)) and (sil_c >= max(min_sil_after, sil_init - max_sil_drop))
            cond_extreme = (min(prs_checked) >= 0.70) and (gap_next >= 3.5) and (sil_c >= 0.40) and (ch_c >= 0.75 * max(ch_init, 1e-6))
            if cond_gain or cond_extreme:
                # Prefer rank maximizing CH ratio + silhouette after deflation
                score_c = float(ch_c / max(ch_init, 1e-6)) + 2.0 * sil_c
                if score_c > best_score:
                    best_score = score_c
                    best_sil = sil_c
                    best_ch = ch_c
                    best_X = X_running.copy()
                    deflated_indices = list(running_idx)

    X_cur = best_X
    sil_cur, ch_cur = best_sil, best_ch
    nuis_cols: List[np.ndarray] = [U[:, m] * S[m] for m in deflated_indices]

    pb_harm = False
    n_pb = 0
    if enable_pseudobatch_scale and len(nuis_cols) > 0:
        nuis_mat = np.column_stack(nuis_cols)
        X_cur, pb_harm, n_pb = _pseudo_batch_harmonize(X_cur, nuis_mat, k, seed)

    X_out = X_cur if (len(deflated_indices) > 0 or pb_harm) else X_clean
    return X_out, {
        "batch_deflated": bool(len(deflated_indices) > 0),
        "n_factors_deflated": int(len(deflated_indices)),
        "deflated_indices": deflated_indices,
        "pseudobatch_harmonized": bool(pb_harm),
        "n_pseudobatches": int(n_pb),
        "sil_init": sil_init,
        "sil_final": sil_cur,
        "ch_init": ch_init,
        "ch_final": ch_cur,
        "subspace_gaps": gaps_checked,
        "loading_prs": prs_checked,
    }


class NACC_C1_MultiBatch(ClusteringMethod):
    """NACC with unsupervised multi-factor SVD + optional pseudo-batch scale harmonization."""

    name = "NACC_C1_MultiBatch"

    def __init__(
        self,
        n_partitions: int = 24,
        pop_size: int = 8,
        n_iters: int = 6,
        alpha_dissim: float = 0.50,
        enable_pseudobatch_scale: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            pop_size=pop_size,
            n_iters=n_iters,
            alpha_dissim=alpha_dissim,
            enable_pseudobatch_scale=enable_pseudobatch_scale,
            **kwargs,
        )
        self.n_partitions = n_partitions
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.alpha_dissim = alpha_dissim
        self.enable_pseudobatch_scale = enable_pseudobatch_scale

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC_C1_MultiBatch":
        t0 = time.perf_counter()
        X_use, batch_info = detect_and_deflate_multifactor_batch(
            X,
            n_clusters=n_clusters,
            seed=seed,
            enable_pseudobatch_scale=self.enable_pseudobatch_scale,
        )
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
        rel["multifactor_batch"] = batch_info
        rel["runtime_sec"] = self.runtime_sec_
        self.reliability_ = rel
        return self
