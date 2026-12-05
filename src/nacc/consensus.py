"""Error-aware and dissimilarity-aware consensus fusion."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.metrics import silhouette_score

from src.utils import extract_clusters_from_consensus, sanitize_input


def compute_partition_weights(
    X: np.ndarray,
    partitions: List[Dict[str, Any]],
    A_list: List[np.ndarray],
    M_list: List[np.ndarray],
    A_bar: np.ndarray,
    beta: float = 4.0,
) -> np.ndarray:
    """Estimate reliability weight w_m for each base partition in [0, 1], sum(w_m)=1."""
    X_clean = sanitize_input(X)
    M_count = len(partitions)
    raw_scores = np.zeros(M_count, dtype=np.float64)

    for m in range(M_count):
        A_m = A_list[m]
        M_m = M_list[m]
        obs = max(float(M_m.sum()), 1.0)
        frob_err = float(np.sum(((A_m - A_bar) ** 2) * M_m) / obs)

        labels_m = partitions[m]["labels"]
        mask = partitions[m].get("present_mask")
        if mask is None:
            mask = labels_m >= 0
        else:
            mask = np.asarray(mask, dtype=bool) & (labels_m >= 0)

        sil_norm = 0.5
        if np.sum(mask) > 4 and len(np.unique(labels_m[mask])) >= 2:
            try:
                sil = float(silhouette_score(X_clean[mask], labels_m[mask]))
                sil_norm = 0.5 * (sil + 1.0)
            except Exception:
                sil_norm = 0.5

        raw_scores[m] = -beta * frob_err + 1.0 * sil_norm

    # Numerically stable softmax
    raw_scores = raw_scores - np.max(raw_scores)
    w = np.exp(raw_scores)
    w = np.maximum(w, 1e-6)
    w /= np.sum(w)
    return w


def error_aware_consensus(
    X: np.ndarray,
    partitions: List[Dict[str, Any]],
    stability_info: Dict[str, Any],
    n_clusters: int,
    use_sample_stability: bool = True,
    use_error_weights: bool = True,
    alpha_dissim: float = 0.5,
    beta: float = 4.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fuse similarity, sample reliability R_m, partition error weights w_m, and dissimilarity D_H."""
    A_list = stability_info["A_list"]
    M_list = stability_info["M_list"]
    A_bar = stability_info["A_bar"]
    R_list = stability_info["R_list"]
    n = A_bar.shape[0]
    M_count = len(A_list)

    if use_error_weights:
        w = compute_partition_weights(X, partitions, A_list, M_list, A_bar, beta=beta)
    else:
        w = np.full(M_count, 1.0 / M_count, dtype=np.float64)

    H_num = np.zeros((n, n), dtype=np.float64)
    D_num = np.zeros((n, n), dtype=np.float64)
    denom = np.zeros((n, n), dtype=np.float64)

    for m in range(M_count):
        A_m = A_list[m]
        M_m = M_list[m]
        R_m = R_list[m] if use_sample_stability else np.ones((n, n), dtype=np.float64)
        D_m = (1.0 - A_m) * M_m

        H_num += w[m] * (M_m * R_m * A_m)
        D_num += w[m] * (M_m * R_m * D_m)
        denom += w[m] * M_m

    H_pos = np.divide(H_num, denom + 1e-8)
    D_H = np.divide(D_num, denom + 1e-8)

    if alpha_dissim > 0.0:
        H_net = np.clip(H_pos - alpha_dissim * D_H, 0.0, None)
        max_h = float(H_net.max())
        if max_h > 1e-8:
            H_net = H_net / max_h
    else:
        H_net = H_pos.copy()

    np.fill_diagonal(H_net, 1.0)
    labels = extract_clusters_from_consensus(H_net, n_clusters=n_clusters, seed=seed)

    # Consensus quality metric (mean off-diagonal certainty: high when near 0 or 1)
    triu = np.triu_indices(n, k=1)
    vals = H_pos[triu]
    consensus_sharpness = float(np.mean(4.0 * ((vals - 0.5) ** 2)))

    return {
        "labels": labels,
        "H_pos": H_pos,
        "D_H": D_H,
        "H_net": H_net,
        "partition_weights": w,
        "consensus_sharpness": consensus_sharpness,
    }
