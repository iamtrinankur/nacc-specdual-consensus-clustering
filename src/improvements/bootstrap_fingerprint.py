"""Gap G7: 5-axis per-cluster reliability fingerprints with paired bootstrap 95% CIs."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence
import numpy as np

from src.base import ClusteringMethod
from src.nacc.perturbations import apply_perturbation
from src.nacc.pipeline import NACC
from src.nacc.reliability import FINGERPRINT_AXES
from src.utils import align_labels, sanitize_input


def compute_bootstrap_fingerprint(
    X: np.ndarray,
    clean_labels: np.ndarray,
    n_clusters: int,
    fit_predict_fn: Any,
    levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    axes: Sequence[str] = FINGERPRINT_AXES,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute 5-axis cluster reliability fingerprints with paired sample-bootstrap 95% CIs."""
    n = len(clean_labels)
    unique_c = sorted(int(c) for c in np.unique(clean_labels))
    rng = np.random.default_rng(seed + 999)

    # Pre-draw stratified/paired bootstrap index arrays for consistent variance estimation
    boot_indices = rng.integers(0, n, size=(n_bootstrap, n))

    ci_fingerprints: Dict[str, Dict[str, Dict[str, float]]] = {str(c): {} for c in unique_c}
    boot_overall_samples: Dict[int, np.ndarray] = {c: np.zeros(n_bootstrap, dtype=np.float64) for c in unique_c}

    for ax_idx, axis in enumerate(axes):
        boot_axis = {c: np.zeros((len(levels), n_bootstrap), dtype=np.float64) for c in unique_c}

        for lvl_idx, lvl in enumerate(levels):
            p_seed = seed + 100 * (ax_idx + 1) + lvl_idx
            X_pert, present_mask, _ = apply_perturbation(X, axis, float(lvl), seed=p_seed)

            if not np.all(present_mask):
                active_idx = np.where(present_mask)[0]
                res = fit_predict_fn(X_pert[active_idx], n_clusters, p_seed)
                pert_full = np.full(n, -1, dtype=int)
                pert_full[active_idx] = res["labels"]
            else:
                active_idx = np.arange(n)
                res = fit_predict_fn(X_pert, n_clusters, p_seed)
                pert_full = res["labels"]

            aligned_active = align_labels(clean_labels[active_idx], pert_full[active_idx])
            aligned_full = np.full(n, -1, dtype=int)
            aligned_full[active_idx] = aligned_active

            # Vectorized bootstrap Jaccard retention per cluster
            for c in unique_c:
                c_clean = (clean_labels == c) & present_mask
                c_pert = (aligned_full == c) & present_mask
                inter_vec = c_clean & c_pert
                union_vec = c_clean | c_pert

                b_inter = np.sum(inter_vec[boot_indices], axis=1)
                b_union = np.sum(union_vec[boot_indices], axis=1)
                boot_axis[c][lvl_idx] = np.where(b_union > 0, b_inter / np.maximum(b_union, 1), 0.0)

        for c in unique_c:
            mean_curve_boot = np.mean(boot_axis[c], axis=0)
            boot_overall_samples[c] += mean_curve_boot / float(len(axes))
            ci_low, ci_med, ci_high = np.quantile(mean_curve_boot, [0.025, 0.50, 0.975])
            ci_fingerprints[str(c)][axis] = {
                "mean": float(np.mean(mean_curve_boot)),
                "median": float(ci_med),
                "ci95_low": float(ci_low),
                "ci95_high": float(ci_high),
                "ci95_width": float(ci_high - ci_low),
            }

    overall_ci: Dict[str, Dict[str, float]] = {}
    for c in unique_c:
        vals = boot_overall_samples[c]
        lo, hi = np.quantile(vals, [0.025, 0.975])
        overall_ci[str(c)] = {
            "mean": float(np.mean(vals)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "ci95_width": float(hi - lo),
        }

    # Pairwise non-overlapping CI heterogeneity check across clusters
    sig_pairs = []
    for i, c1 in enumerate(unique_c):
        for c2 in unique_c[i + 1 :]:
            a = overall_ci[str(c1)]
            b = overall_ci[str(c2)]
            disjoint = (a["ci95_low"] > b["ci95_high"]) or (b["ci95_low"] > a["ci95_high"])
            if disjoint:
                sig_pairs.append([int(c1), int(c2)])

    means = [v["mean"] for v in overall_ci.values()]
    spread = float(max(means) - min(means)) if len(means) >= 2 else 0.0
    mean_ci_width = float(np.mean([v["ci95_width"] for v in overall_ci.values()])) if overall_ci else 0.0

    return {
        "cluster_ci_fingerprints": ci_fingerprints,
        "cluster_overall_ci": overall_ci,
        "reliability_heterogeneity_spread": spread,
        "mean_overall_ci95_width": mean_ci_width,
        "significant_heterogeneous_pairs": sig_pairs,
        "n_bootstrap": int(n_bootstrap),
    }


class NACC_G7_BootstrapFP(ClusteringMethod):
    """NACC with paired bootstrap 95% CI 5-axis cluster reliability fingerprints."""

    name = "NACC_G7_BootstrapFP"

    def __init__(
        self,
        n_partitions: int = 20,
        pop_size: int = 6,
        n_iters: int = 4,
        alpha_dissim: float = 0.5,
        n_bootstrap: int = 200,
        fingerprint_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            pop_size=pop_size,
            n_iters=n_iters,
            alpha_dissim=alpha_dissim,
            n_bootstrap=n_bootstrap,
            **kwargs,
        )
        self.n_partitions = n_partitions
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.alpha_dissim = alpha_dissim
        self.n_bootstrap = n_bootstrap
        self.fingerprint_levels = fingerprint_levels

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC_G7_BootstrapFP":
        t0 = time.perf_counter()
        X_clean = sanitize_input(X)
        k = min(max(2, n_clusters), X_clean.shape[0])

        base_nacc = NACC(
            variant="V6",
            opt_mode="hybrid",
            n_partitions=self.n_partitions,
            pop_size=self.pop_size,
            n_iters=self.n_iters,
            alpha_dissim=self.alpha_dissim,
            compute_fingerprint=False,
        )
        res = base_nacc._fit_core(X_clean, n_clusters=k, seed=seed, allow_fp=False)
        labels = res.pop("labels")

        boot_fp = compute_bootstrap_fingerprint(
            X_clean,
            labels,
            n_clusters=k,
            fit_predict_fn=lambda Xp, kc, sd: base_nacc._fit_core(Xp, kc, sd, allow_fp=False),
            levels=self.fingerprint_levels,
            n_bootstrap=self.n_bootstrap,
            seed=seed,
        )
        res["bootstrap_fingerprint"] = boot_fp
        self.runtime_sec_ = float(time.perf_counter() - t0)
        res["runtime_sec"] = self.runtime_sec_
        self.labels_ = labels
        self.reliability_ = res
        return self
