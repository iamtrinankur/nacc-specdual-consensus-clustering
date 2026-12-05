"""Sample-level stability analysis and Core / Halo / Uncertain modeling."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from src.utils import align_labels, coassociation_matrix, extract_clusters_from_consensus


def compute_sample_stability(
    partitions: List[Dict[str, Any]],
    n_clusters: int,
    core_thresh: float = 0.80,
    halo_thresh: float = 0.50,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute sample stability scores, Core/Halo/Uncertain groups, and R_m matrices."""
    if not partitions:
        raise ValueError("partitions list must be non-empty.")

    n = len(partitions[0]["labels"])
    M_count = len(partitions)

    A_list: List[np.ndarray] = []
    M_list: List[np.ndarray] = []
    sum_AM = np.zeros((n, n), dtype=np.float64)
    sum_M = np.zeros((n, n), dtype=np.float64)

    for part in partitions:
        A_m, M_m = coassociation_matrix(part["labels"], part.get("present_mask"))
        A_list.append(A_m)
        M_list.append(M_m)
        sum_AM += A_m * M_m
        sum_M += M_m

    A_bar = np.divide(sum_AM, sum_M + 1e-8)
    np.fill_diagonal(A_bar, 1.0)
    ref_labels = extract_clusters_from_consensus(A_bar, n_clusters=n_clusters, seed=seed)

    # Align each partition and tabulate assignment probabilities per sample
    k_max = max(n_clusters, int(ref_labels.max()) + 1)
    vote_counts = np.zeros((n, k_max + 1), dtype=np.float64)
    present_counts = np.zeros(n, dtype=np.float64)

    for part in partitions:
        aligned = align_labels(ref_labels, part["labels"])
        mask = part.get("present_mask")
        if mask is None:
            mask = aligned >= 0
        else:
            mask = np.asarray(mask, dtype=bool) & (aligned >= 0)
        for i in np.where(mask)[0]:
            lbl = int(aligned[i])
            if lbl >= vote_counts.shape[1]:
                pad = np.zeros((n, lbl - vote_counts.shape[1] + 1), dtype=np.float64)
                vote_counts = np.hstack([vote_counts, pad])
            vote_counts[i, lbl] += 1.0
            present_counts[i] += 1.0

    probs = np.divide(vote_counts, np.maximum(present_counts[:, None], 1.0))
    stability_scores = probs.max(axis=1)
    # Normalized assignment entropy in [0, 1]
    denom = np.log(max(2, n_clusters))
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(probs > 1e-12, probs * np.log(probs), 0.0), axis=1) / denom
    ent = np.clip(ent, 0.0, 1.0)

    groups = np.empty(n, dtype=object)
    for i, s in enumerate(stability_scores):
        if s >= core_thresh:
            groups[i] = "Core"
        elif s >= halo_thresh:
            groups[i] = "Halo"
        else:
            groups[i] = "Uncertain"

    # Per-partition sample reliability matrix R_m
    R_list: List[np.ndarray] = []
    for m in range(M_count):
        A_m = A_list[m]
        M_m = M_list[m]
        diff = np.abs(A_m - A_bar) * M_m
        row_obs = np.maximum(M_m.sum(axis=1), 1.0)
        e_mi = diff.sum(axis=1) / row_obs
        r_mi = np.clip(stability_scores * (1.0 - e_mi), 0.05, 1.0)
        R_m = np.sqrt(np.outer(r_mi, r_mi))
        R_list.append(R_m)

    n_core = int(np.sum(groups == "Core"))
    n_halo = int(np.sum(groups == "Halo"))
    n_unc = int(np.sum(groups == "Uncertain"))

    return {
        "stability_scores": stability_scores,
        "entropy": ent,
        "groups": groups,
        "group_counts": {"Core": n_core, "Halo": n_halo, "Uncertain": n_unc},
        "group_proportions": {
            "Core": float(n_core / n),
            "Halo": float(n_halo / n),
            "Uncertain": float(n_unc / n),
        },
        "A_list": A_list,
        "M_list": M_list,
        "A_bar": A_bar,
        "R_list": R_list,
        "ref_labels": ref_labels,
    }
