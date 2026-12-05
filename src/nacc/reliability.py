"""Per-cluster 5-axis reliability fingerprint & noise-response profiling."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence
import numpy as np

from src.nacc.perturbations import apply_perturbation
from src.utils import align_labels


FINGERPRINT_AXES = (
    "additive_noise",
    "feature_dropout",
    "sample_resampling",
    "distribution_shift",
    "batch_effect",
)


def compute_cluster_reliability_fingerprint(
    X: np.ndarray,
    clean_labels: np.ndarray,
    n_clusters: int,
    fit_predict_fn: Callable[[np.ndarray, int, int], Dict[str, Any]],
    levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    axes: Sequence[str] = FINGERPRINT_AXES,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure per-cluster retention and sample stability across 5 perturbation axes.

    Parameters
    ----------
    X:
        Clean standardized feature matrix.
    clean_labels:
        Reference cluster assignments on clean data.
    n_clusters:
        Number of clusters.
    fit_predict_fn:
        Callable ``(X_pert, n_clusters, seed) -> {"labels": ..., "stability_scores": ...}``.
    levels:
        Perturbation severities in (0, 1].
    axes:
        Perturbation axes defining the reliability fingerprint.
    """
    unique_c = sorted(int(c) for c in np.unique(clean_labels))
    curves: Dict[str, Dict[str, List[float]]] = {}
    cluster_fingerprints: Dict[int, Dict[str, float]] = {c: {} for c in unique_c}

    for ax_idx, axis in enumerate(axes):
        overall_ret = []
        overall_stab = []
        per_cluster_ret: Dict[int, List[float]] = {c: [] for c in unique_c}

        for lvl_idx, lvl in enumerate(levels):
            p_seed = seed + 100 * (ax_idx + 1) + lvl_idx
            X_pert, present_mask, _ = apply_perturbation(X, axis, float(lvl), seed=p_seed)

            # Restrict fit to active samples when resampling drops rows, then scatter back
            if not np.all(present_mask):
                active_idx = np.where(present_mask)[0]
                res = fit_predict_fn(X_pert[active_idx], n_clusters, p_seed)
                pert_labels_full = np.full(len(clean_labels), -1, dtype=int)
                pert_labels_full[active_idx] = res["labels"]
                stab_arr = res.get("stability_scores")
                mean_stab = float(np.mean(stab_arr)) if stab_arr is not None else 0.0
            else:
                active_idx = np.arange(len(clean_labels))
                res = fit_predict_fn(X_pert, n_clusters, p_seed)
                pert_labels_full = res["labels"]
                stab_arr = res.get("stability_scores")
                mean_stab = float(np.mean(stab_arr)) if stab_arr is not None else 0.0

            aligned_active = align_labels(clean_labels[active_idx], pert_labels_full[active_idx])
            aligned_full = np.full(len(clean_labels), -1, dtype=int)
            aligned_full[active_idx] = aligned_active

            ret_vals = []
            for c in unique_c:
                clean_set = set(np.where((clean_labels == c) & present_mask)[0].tolist())
                pert_set = set(np.where((aligned_full == c) & present_mask)[0].tolist())
                union = len(clean_set | pert_set)
                jac = float(len(clean_set & pert_set) / union) if union > 0 else 0.0
                per_cluster_ret[c].append(jac)
                ret_vals.append(jac)

            overall_ret.append(float(np.mean(ret_vals)))
            overall_stab.append(mean_stab)

        curves[axis] = {
            "levels": [float(l) for l in levels],
            "mean_retention": overall_ret,
            "mean_stability": overall_stab,
            "per_cluster_retention": {str(c): per_cluster_ret[c] for c in unique_c},
        }
        for c in unique_c:
            cluster_fingerprints[c][axis] = float(np.mean(per_cluster_ret[c]))

    # Summarize global reliability gap (max - min cluster mean AUC) showing heterogeneity
    cluster_means = {c: float(np.mean(list(fp.values()))) for c, fp in cluster_fingerprints.items()}
    heterogeneity_spread = (
        float(max(cluster_means.values()) - min(cluster_means.values())) if len(cluster_means) >= 2 else 0.0
    )

    return {
        "cluster_fingerprints": {str(c): fp for c, fp in cluster_fingerprints.items()},
        "cluster_overall_reliability": {str(c): v for c, v in cluster_means.items()},
        "reliability_heterogeneity_spread": heterogeneity_spread,
        "curves": curves,
    }
