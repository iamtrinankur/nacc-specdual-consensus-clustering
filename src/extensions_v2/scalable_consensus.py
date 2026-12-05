"""Part C3: Linear-time O(n) anchor-weighted & sparse bipartite integration for NACC (referencing G2)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score

from src.base import ClusteringMethod
from src.nacc.base_clustering import compute_divi_feature_gates, generate_noise_aware_base_partitions
from src.nacc.feature_opt import optimize_features
from src.utils import align_labels, sanitize_input


def scalable_error_aware_consensus(
    X: np.ndarray,
    partitions: List[Dict[str, Any]],
    n_clusters: int,
    n_anchors: Optional[int] = None,
    core_thresh: float = 0.80,
    halo_thresh: float = 0.50,
    beta: float = 4.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """O(n) anchor-bipartite integration of NACC's w_m, R_m, and Core/Halo modeling.

    Avoids materializing any O(n^2) n x n co-association matrix by:
      1) Computing sample-to-anchor co-association blocks (n x n_a, n_a <= 256).
      2) Estimating sample stability s_i, error r_mi, and partition weights w_m in O(n * n_a * M).
      3) Factorizing the weighted sparse/bipartite incidence matrix U_tilde in O(n * M * K^2)
         via degree-normalized TruncatedSVD (mathematically equivalent to spectral clustering
         on U_tilde @ U_tilde.T = H^+ without forming H^+).
    """
    Xc = sanitize_input(X)
    n, p = Xc.shape
    M_count = len(partitions)
    k = min(max(2, n_clusters), n)
    rng = np.random.default_rng(seed)

    if n_anchors is None:
        n_anchors = min(n, max(32, min(256, int(round(4.0 * np.sqrt(n))))))
    else:
        n_anchors = min(n, max(8, int(n_anchors)))

    anc_idx = np.sort(rng.choice(n, size=n_anchors, replace=False))

    # Step 1: Build sample-to-anchor co-association blocks A_anc_m (n x n_a) and masks M_anc_m
    A_anc_list: List[np.ndarray] = []
    M_anc_list: List[np.ndarray] = []
    sum_AM = np.zeros((n, n_anchors), dtype=np.float64)
    sum_M = np.zeros((n, n_anchors), dtype=np.float64)

    for part in partitions:
        lbl = np.asarray(part["labels"], dtype=int)
        mask = part.get("present_mask")
        if mask is None:
            present = lbl >= 0
        else:
            present = np.asarray(mask, dtype=bool) & (lbl >= 0)

        lbl_anc = lbl[anc_idx]
        pres_anc = present[anc_idx]
        M_anc = np.outer(present, pres_anc).astype(np.float64)
        A_anc = (lbl[:, None] == lbl_anc[None, :]).astype(np.float64) * M_anc
        A_anc_list.append(A_anc)
        M_anc_list.append(M_anc)
        sum_AM += A_anc
        sum_M += M_anc

    A_bar_anc = np.divide(sum_AM, sum_M + 1e-8)

    # Step 2: Fast bipartite SVD reference partition for alignment & sample stability (O(n M K))
    inc_blocks: List[np.ndarray] = []
    for part in partitions:
        lbl = np.asarray(part["labels"], dtype=int)
        mask = part.get("present_mask")
        present = (lbl >= 0) if mask is None else (np.asarray(mask, dtype=bool) & (lbl >= 0))
        u_vals = np.unique(lbl[present])
        if len(u_vals) == 0:
            continue
        col_map = {int(c): idx for idx, c in enumerate(u_vals)}
        U_m = np.zeros((n, len(u_vals)), dtype=np.float64)
        valid_i = np.where(present)[0]
        cols = [col_map[int(lbl[i])] for i in valid_i]
        U_m[valid_i, cols] = 1.0
        inc_blocks.append(U_m)

    U_raw = np.hstack(inc_blocks) if inc_blocks else np.ones((n, 1), dtype=np.float64)
    deg0 = np.maximum(U_raw @ U_raw.sum(axis=0), 1.0)
    U_norm0 = U_raw / np.sqrt(deg0)[:, None]
    n_comp = min(k, U_norm0.shape[1], max(1, n - 1))
    if n_comp >= 2:
        Z0 = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(U_norm0)
    else:
        Z0 = U_norm0
    row_n0 = np.linalg.norm(Z0, axis=1, keepdims=True)
    Z0 = Z0 / np.maximum(row_n0, 1e-8)
    km_cls = MiniBatchKMeans if n > 2000 else KMeans
    ref_labels = km_cls(n_clusters=k, n_init=5, random_state=seed).fit_predict(Z0).astype(int)

    # Tabulate aligned assignment probabilities for sample stability & Core/Halo/Uncertain
    vote_counts = np.zeros((n, k + 2), dtype=np.float64)
    present_counts = np.zeros(n, dtype=np.float64)
    for part in partitions:
        aligned = align_labels(ref_labels, part["labels"])
        mask = part.get("present_mask")
        present = (aligned >= 0) if mask is None else (np.asarray(mask, dtype=bool) & (aligned >= 0))
        valid_i = np.where(present)[0]
        for i in valid_i:
            c_id = int(aligned[i])
            if c_id >= vote_counts.shape[1]:
                vote_counts = np.hstack([vote_counts, np.zeros((n, c_id - vote_counts.shape[1] + 1))])
            vote_counts[i, c_id] += 1.0
            present_counts[i] += 1.0

    probs = np.divide(vote_counts, np.maximum(present_counts[:, None], 1.0))
    stability_scores = probs.max(axis=1)
    denom_ent = np.log(max(2, n_clusters))
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(probs > 1e-12, probs * np.log(probs), 0.0), axis=1) / denom_ent
    ent = np.clip(ent, 0.0, 1.0)
    groups = np.where(
        stability_scores >= core_thresh,
        "Core",
        np.where(stability_scores >= halo_thresh, "Halo", "Uncertain"),
    )

    # Step 3: O(n * n_a * M) partition weights w_m and sample reliability vectors r_m
    raw_scores = np.zeros(M_count, dtype=np.float64)
    r_vecs: List[np.ndarray] = []
    # Subsample up to 400 samples for fast Silhouette scoring inside w_m
    sil_idx = np.sort(rng.choice(n, size=min(n, 400), replace=False)) if n > 400 else np.arange(n)

    for m in range(M_count):
        A_anc = A_anc_list[m]
        M_anc = M_anc_list[m]
        obs = max(float(M_anc.sum()), 1.0)
        frob_err = float(np.sum(((A_anc - A_bar_anc) ** 2) * M_anc) / obs)

        row_obs = np.maximum(M_anc.sum(axis=1), 1.0)
        e_mi = np.sum(np.abs(A_anc - A_bar_anc) * M_anc, axis=1) / row_obs
        r_m = np.clip(stability_scores * (1.0 - e_mi), 0.05, 1.0)
        r_vecs.append(r_m)

        lbl_m = np.asarray(partitions[m]["labels"], dtype=int)
        sub_mask = lbl_m[sil_idx] >= 0
        sil_norm = 0.5
        if np.sum(sub_mask) > 4 and len(np.unique(lbl_m[sil_idx][sub_mask])) >= 2:
            try:
                sil = float(silhouette_score(Xc[sil_idx][sub_mask], lbl_m[sil_idx][sub_mask]))
                sil_norm = 0.5 * (sil + 1.0)
            except Exception:
                sil_norm = 0.5
        raw_scores[m] = -beta * frob_err + sil_norm

    raw_scores -= np.max(raw_scores)
    w = np.exp(raw_scores)
    w = np.maximum(w, 1e-6)
    w /= np.sum(w)

    # Step 4: Reliability-weighted bipartite spectral embedding without n x n matrix
    weighted_blocks: List[np.ndarray] = []
    for m, part in enumerate(partitions):
        lbl = np.asarray(part["labels"], dtype=int)
        mask = part.get("present_mask")
        present = (lbl >= 0) if mask is None else (np.asarray(mask, dtype=bool) & (lbl >= 0))
        u_vals = np.unique(lbl[present])
        if len(u_vals) == 0:
            continue
        col_map = {int(c): idx for idx, c in enumerate(u_vals)}
        U_m = np.zeros((n, len(u_vals)), dtype=np.float64)
        valid_i = np.where(present)[0]
        cols = [col_map[int(lbl[i])] for i in valid_i]
        U_m[valid_i, cols] = np.sqrt(w[m]) * r_vecs[m][valid_i]
        weighted_blocks.append(U_m)

    U_tilde = np.hstack(weighted_blocks) if weighted_blocks else np.ones((n, 1), dtype=np.float64)
    # Implicit degree vector d_i = (U_tilde @ (U_tilde.T @ 1))_i
    col_sums = U_tilde.sum(axis=0)
    deg = np.maximum(U_tilde @ col_sums, 1e-8)
    U_sym = U_tilde / np.sqrt(deg)[:, None]
    n_comp_f = min(k, U_sym.shape[1], max(1, n - 1))
    if n_comp_f >= 2:
        Z = TruncatedSVD(n_components=n_comp_f, random_state=seed).fit_transform(U_sym)
    else:
        Z = U_sym
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-8)
    labels = km_cls(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z).astype(int)

    # Estimate consensus sharpness on anchor block
    sharpness = float(np.mean(4.0 * ((A_bar_anc - 0.5) ** 2)))
    n_core = int(np.sum(groups == "Core"))
    n_halo = int(np.sum(groups == "Halo"))
    n_unc = int(np.sum(groups == "Uncertain"))

    return {
        "labels": labels,
        "partition_weights": w,
        "stability_scores": stability_scores,
        "entropy": ent,
        "groups": groups,
        "group_counts": {"Core": n_core, "Halo": n_halo, "Uncertain": n_unc},
        "group_proportions": {
            "Core": float(n_core / n),
            "Halo": float(n_halo / n),
            "Uncertain": float(n_unc / n),
        },
        "consensus_sharpness": sharpness,
        "n_anchors": int(n_anchors),
    }


class NACC_Scalable(ClusteringMethod):
    """O(n) anchor-bipartite NACC integrating feature optimization, w_m, R_m, and Core/Halo."""

    name = "NACC_Scalable"

    def __init__(
        self,
        n_partitions: int = 24,
        pop_size: int = 8,
        n_iters: int = 6,
        n_anchors: Optional[int] = None,
        use_feature_opt: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            pop_size=pop_size,
            n_iters=n_iters,
            n_anchors=n_anchors,
            use_feature_opt=use_feature_opt,
            **kwargs,
        )
        self.n_partitions = n_partitions
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.n_anchors = n_anchors
        self.use_feature_opt = use_feature_opt

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC_Scalable":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n, p = Xc.shape
        k = min(max(2, n_clusters), n)

        if self.use_feature_opt:
            # Subsample up to 400 rows for O(1)-in-n feature optimization when n is huge
            if n > 400:
                idx_opt = np.linspace(0, n - 1, 400, dtype=int)
                w_feat, opt_info = optimize_features(
                    Xc[idx_opt], n_clusters=k, mode="hybrid", seed=seed, pop_size=self.pop_size, n_iters=self.n_iters
                )
            else:
                w_feat, opt_info = optimize_features(
                    Xc, n_clusters=k, mode="hybrid", seed=seed, pop_size=self.pop_size, n_iters=self.n_iters
                )
        else:
            w_feat = compute_divi_feature_gates(Xc)
            opt_info = {"mode": "divi_filter"}

        # Generate base partitions; use fast kmeans/gmm views when n > 1000 so Ward doesn't hit O(n^2)
        base_algos = ("kmeans", "gmm") if n > 1000 else ("kmeans", "agglomerative", "gmm")
        parts = generate_noise_aware_base_partitions(
            Xc,
            n_clusters=k,
            n_partitions=self.n_partitions,
            seed=seed + 17,
            feature_weights=w_feat,
            base_algos=base_algos,
        )

        cons = scalable_error_aware_consensus(
            Xc, parts, n_clusters=k, n_anchors=self.n_anchors, seed=seed
        )
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.labels_ = cons.pop("labels")
        cons["feature_weights"] = w_feat
        cons["opt_info"] = opt_info
        cons["runtime_sec"] = self.runtime_sec_
        self.reliability_ = cons
        return self
