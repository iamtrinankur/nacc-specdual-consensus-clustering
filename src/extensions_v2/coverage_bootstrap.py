"""Part C4: Refit-based & BCa bootstrap 95% confidence intervals for 5-axis reliability fingerprints."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from src.base import ClusteringMethod
from src.nacc.perturbations import apply_perturbation
from src.nacc.pipeline import NACC
from src.nacc.reliability import FINGERPRINT_AXES
from src.utils import align_labels, sanitize_input


def _compute_retention_point(
    X: np.ndarray,
    n_clusters: int,
    fit_predict_fn: Callable[[np.ndarray, int, int], Dict[str, Any]],
    levels: Sequence[float],
    axes: Sequence[str],
    seed: int,
) -> Dict[int, Dict[str, float]]:
    """Compute per-cluster mean Jaccard retention across axes and levels."""
    res_clean = fit_predict_fn(X, n_clusters, seed)
    clean_labels = np.asarray(res_clean["labels"], dtype=int)
    unique_c = sorted(int(c) for c in np.unique(clean_labels))
    out: Dict[int, Dict[str, float]] = {c: {} for c in unique_c}

    for ax_idx, axis in enumerate(axes):
        per_c_vals = {c: [] for c in unique_c}
        for lvl_idx, lvl in enumerate(levels):
            p_seed = seed + 100 * (ax_idx + 1) + lvl_idx
            X_pert, present_mask, _ = apply_perturbation(X, axis, float(lvl), seed=p_seed)
            active_idx = np.where(present_mask)[0]
            res_p = fit_predict_fn(X_pert[active_idx], n_clusters, p_seed)
            aligned = align_labels(clean_labels[active_idx], np.asarray(res_p["labels"], dtype=int))
            pert_full = np.full(len(clean_labels), -1, dtype=int)
            pert_full[active_idx] = aligned

            for c in unique_c:
                c_clean = (clean_labels == c) & present_mask
                c_pert = (pert_full == c) & present_mask
                union = int(np.sum(c_clean | c_pert))
                inter = int(np.sum(c_clean & c_pert))
                per_c_vals[c].append(float(inter / union) if union > 0 else 0.0)
        for c in unique_c:
            out[c][axis] = float(np.mean(per_c_vals[c]))
    return out


def _bca_interval(theta_hat: float, boot_vals: np.ndarray, jack_vals: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    """Compute Efron's Bias-Corrected and Accelerated (BCa) confidence interval."""
    B = len(boot_vals)
    if B < 10 or np.std(boot_vals) < 1e-10:
        lo, hi = float(np.quantile(boot_vals, alpha / 2.0)), float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
        return lo, hi

    prop_less = float(np.mean(boot_vals < theta_hat))
    prop_less = min(max(prop_less, 1.0 / (2.0 * B)), 1.0 - 1.0 / (2.0 * B))
    z0 = float(norm.ppf(prop_less))

    if len(jack_vals) >= 3 and np.std(jack_vals) > 1e-12:
        j_mean = float(np.mean(jack_vals))
        diff = j_mean - jack_vals
        denom = 6.0 * (float(np.sum(diff ** 2)) ** 1.5)
        acc = float(np.sum(diff ** 3)) / denom if denom > 1e-12 else 0.0
        acc = float(np.clip(acc, -0.25, 0.25))
    else:
        acc = 0.0

    z_lo = float(norm.ppf(alpha / 2.0))
    z_hi = float(norm.ppf(1.0 - alpha / 2.0))

    def _adj_q(z_a: float) -> float:
        num = z0 + z_a
        den = max(1.0 - acc * num, 1e-6)
        return float(np.clip(norm.cdf(z0 + num / den), 0.005, 0.995))

    q_lo = _adj_q(z_lo)
    q_hi = _adj_q(z_hi)
    if q_lo > q_hi:
        q_lo, q_hi = q_hi, q_lo
    return float(np.quantile(boot_vals, q_lo)), float(np.quantile(boot_vals, q_hi))


def compute_refit_bca_fingerprint(
    X: np.ndarray,
    clean_labels: np.ndarray,
    n_clusters: int,
    fit_predict_fn: Callable[[np.ndarray, int, int], Dict[str, Any]],
    levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    axes: Sequence[str] = FINGERPRINT_AXES,
    n_bootstrap: int = 80,
    n_jackknife_groups: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Refit-based cluster-stratified bootstrap + BCa 95% CIs for cluster reliability fingerprints.

    Unlike G7's fixed-fit indicator resampling (which under-covers population cluster
    retention by ignoring clustering estimation variance), this refits the clustering
    model on cluster-stratified bootstrap resamples of X and applies BCa correction.
    """
    n = X.shape[0]
    unique_c = sorted(int(c) for c in np.unique(clean_labels))
    rng = np.random.default_rng(seed + 777)

    # Point estimate on observed X
    point_fp = _compute_retention_point(X, n_clusters, fit_predict_fn, levels, axes, seed)
    point_overall = {c: float(np.mean([point_fp[c][a] for a in axes])) for c in unique_c}

    # Pre-compute cluster indices for stratified bootstrap (preserving cluster existence)
    c_indices = {c: np.where(clean_labels == c)[0] for c in unique_c}

    boot_overall = {c: np.zeros(n_bootstrap, dtype=np.float64) for c in unique_c}
    boot_axes = {c: {a: np.zeros(n_bootstrap, dtype=np.float64) for a in axes} for c in unique_c}

    for b in range(n_bootstrap):
        b_idx = np.concatenate([rng.choice(c_indices[c], size=len(c_indices[c]), replace=True) for c in unique_c])
        Xb = X[b_idx]
        # Refit clean clustering on bootstrap sample and align cluster IDs back to original labels
        res_b_clean = fit_predict_fn(Xb, n_clusters, seed + 1000 + b)
        b_clean_lbl = align_labels(clean_labels[b_idx], np.asarray(res_b_clean["labels"], dtype=int))

        for ax_idx, axis in enumerate(axes):
            vals_lvl = []
            for lvl_idx, lvl in enumerate(levels):
                p_seed = seed + 5000 + 100 * b + 10 * ax_idx + lvl_idx
                Xp, pmask, _ = apply_perturbation(Xb, axis, float(lvl), seed=p_seed)
                act = np.where(pmask)[0]
                res_bp = fit_predict_fn(Xp[act], n_clusters, p_seed)
                aligned_bp = align_labels(b_clean_lbl[act], np.asarray(res_bp["labels"], dtype=int))
                pert_full = np.full(len(b_idx), -1, dtype=int)
                pert_full[act] = aligned_bp
                lvl_ret = {}
                for c in unique_c:
                    cc = (b_clean_lbl == c) & pmask
                    cp = (pert_full == c) & pmask
                    u = int(np.sum(cc | cp))
                    i = int(np.sum(cc & cp))
                    lvl_ret[c] = float(i / u) if u > 0 else 0.0
                vals_lvl.append(lvl_ret)
            for c in unique_c:
                ax_m = float(np.mean([vr[c] for vr in vals_lvl]))
                boot_axes[c][axis][b] = ax_m
                boot_overall[c][b] += ax_m / float(len(axes))

    # Grouped jackknife for BCa acceleration constant
    g = min(n_jackknife_groups, max(3, n // 5))
    perm = np.arange(n)
    folds = np.array_split(perm, g)
    jack_overall = {c: np.zeros(g, dtype=np.float64) for c in unique_c}
    for j_idx, drop_idx in enumerate(folds):
        keep_mask = np.ones(n, dtype=bool)
        keep_mask[drop_idx] = False
        Xj = X[keep_mask]
        res_jc = fit_predict_fn(Xj, n_clusters, seed + 9000 + j_idx)
        j_clean_lbl = align_labels(clean_labels[keep_mask], np.asarray(res_jc["labels"], dtype=int))
        for ax_idx, axis in enumerate(axes):
            lvl_rets = {c: [] for c in unique_c}
            for lvl_idx, lvl in enumerate(levels):
                p_seed = seed + 9500 + 100 * j_idx + 10 * ax_idx + lvl_idx
                Xp, pmask, _ = apply_perturbation(Xj, axis, float(lvl), seed=p_seed)
                act = np.where(pmask)[0]
                res_jp = fit_predict_fn(Xp[act], n_clusters, p_seed)
                al_jp = align_labels(j_clean_lbl[act], np.asarray(res_jp["labels"], dtype=int))
                pf = np.full(len(Xj), -1, dtype=int)
                pf[act] = al_jp
                for c in unique_c:
                    cc = (j_clean_lbl == c) & pmask
                    cp = (pf == c) & pmask
                    u = int(np.sum(cc | cp))
                    i = int(np.sum(cc & cp))
                    lvl_rets[c].append(float(i / u) if u > 0 else 0.0)
            for c in unique_c:
                jack_overall[c][j_idx] += float(np.mean(lvl_rets[c])) / float(len(axes))

    overall_ci: Dict[str, Dict[str, float]] = {}
    for c in unique_c:
        lo_bca, hi_bca = _bca_interval(point_overall[c], boot_overall[c], jack_overall[c])
        lo_pct, hi_pct = np.quantile(boot_overall[c], [0.025, 0.975])
        overall_ci[str(c)] = {
            "point_estimate": float(point_overall[c]),
            "boot_mean": float(np.mean(boot_overall[c])),
            "bca_ci95_low": float(lo_bca),
            "bca_ci95_high": float(hi_bca),
            "bca_ci95_width": float(hi_bca - lo_bca),
            "pct_ci95_low": float(lo_pct),
            "pct_ci95_high": float(hi_pct),
            "pct_ci95_width": float(hi_pct - lo_pct),
        }

    return {
        "cluster_overall_ci": overall_ci,
        "mean_bca_ci95_width": float(np.mean([v["bca_ci95_width"] for v in overall_ci.values()])),
        "mean_pct_ci95_width": float(np.mean([v["pct_ci95_width"] for v in overall_ci.values()])),
        "n_bootstrap": int(n_bootstrap),
    }


class NACC_C4_BCaFP(ClusteringMethod):
    """NACC with refit-based cluster-stratified BCa 95% reliability intervals."""

    name = "NACC_C4_BCaFP"

    def __init__(
        self,
        n_partitions: int = 16,
        pop_size: int = 6,
        n_iters: int = 4,
        n_bootstrap: int = 60,
        fingerprint_levels: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            pop_size=pop_size,
            n_iters=n_iters,
            n_bootstrap=n_bootstrap,
            **kwargs,
        )
        self.n_partitions = n_partitions
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.n_bootstrap = n_bootstrap
        self.fingerprint_levels = fingerprint_levels

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC_C4_BCaFP":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        k = min(max(2, n_clusters), Xc.shape[0])
        base = NACC(
            variant="V6",
            opt_mode="hybrid",
            n_partitions=self.n_partitions,
            pop_size=self.pop_size,
            n_iters=self.n_iters,
            compute_fingerprint=False,
        )
        res = base._fit_core(Xc, n_clusters=k, seed=seed, allow_fp=False)
        labels = res.pop("labels")

        bfp = compute_refit_bca_fingerprint(
            Xc,
            labels,
            n_clusters=k,
            fit_predict_fn=lambda Xp, kc, sd: base._fit_core(Xp, kc, sd, allow_fp=False),
            levels=self.fingerprint_levels,
            n_bootstrap=self.n_bootstrap,
            seed=seed,
        )
        res["bca_bootstrap_fingerprint"] = bfp
        self.runtime_sec_ = float(time.perf_counter() - t0)
        res["runtime_sec"] = self.runtime_sec_
        self.labels_ = labels
        self.reliability_ = res
        return self
