"""Part C2: Label-free cluster count (K) estimation for NACC and established baselines."""

from __future__ import annotations

import time
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.base import ClusteringMethod
from src.improvements.pareto_feature_opt import compute_winsor_bc_gates
from src.nacc.base_clustering import compute_divi_feature_gates, generate_noise_aware_base_partitions
from src.nacc.consensus import error_aware_consensus
from src.nacc.pipeline import NACC
from src.nacc.stability import compute_sample_stability
from src.utils import coassociation_matrix, sanitize_input


def estimate_k_silhouette(X: np.ndarray, k_min: int = 2, k_max: int = 10, seed: int = 42) -> Tuple[int, Dict[int, float]]:
    """Established estimator 1: Mean Silhouette maximization over KMeans."""
    Xc = sanitize_input(X)
    n = Xc.shape[0]
    hi = min(k_max, max(k_min, n - 1))
    scores: Dict[int, float] = {}
    for k in range(k_min, hi + 1):
        lbl = KMeans(n_clusters=k, n_init=8, random_state=seed).fit_predict(Xc)
        scores[k] = float(silhouette_score(Xc, lbl)) if len(np.unique(lbl)) >= 2 else -1.0
    best_k = max(scores, key=lambda k: scores[k])
    return int(best_k), scores


def estimate_k_gap(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    n_refs: int = 10,
    seed: int = 42,
) -> Tuple[int, Dict[int, float]]:
    """Established estimator 2: Tibshirani et al. (2001) Gap statistic (PCA bounding box)."""
    Xc = sanitize_input(X)
    n, p = Xc.shape
    hi = min(k_max, max(k_min, n - 1))
    rng = np.random.default_rng(seed)

    # Project to top min(n-1, p, 30) PCs for tractable uniform reference generation
    Xc_c = Xc - Xc.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc_c, full_matrices=False)
    d_proj = min(30, Vt.shape[0])
    Xp = Xc_c @ Vt[:d_proj].T
    mins = Xp.min(axis=0)
    maxs = Xp.max(axis=0)

    def _log_wk(mat: np.ndarray, k: int, sd: int) -> float:
        km = KMeans(n_clusters=k, n_init=5, max_iter=80, random_state=sd).fit(mat)
        return float(np.log(max(km.inertia_, 1e-12)))

    gaps: Dict[int, float] = {}
    sks: Dict[int, float] = {}
    for k in range(k_min, hi + 1):
        lw_obs = _log_wk(Xp, k, seed)
        lw_refs = []
        for r in range(n_refs):
            X_ref = rng.uniform(mins, maxs, size=(n, d_proj))
            lw_refs.append(_log_wk(X_ref, k, seed + 100 + r))
        mean_ref = float(np.mean(lw_refs))
        sd_ref = float(np.std(lw_refs, ddof=1)) if n_refs > 1 else 0.0
        sk = sd_ref * np.sqrt(1.0 + 1.0 / n_refs)
        gaps[k] = mean_ref - lw_obs
        sks[k] = float(sk)

    ks = sorted(gaps.keys())
    best_k = ks[-1]
    for idx in range(len(ks) - 1):
        k_cur, k_nxt = ks[idx], ks[idx + 1]
        if gaps[k_cur] >= gaps[k_nxt] - sks[k_nxt]:
            best_k = k_cur
            break
    return int(best_k), gaps


def estimate_k_pac(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    n_partitions: int = 16,
    u1: float = 0.10,
    u2: float = 0.90,
    seed: int = 42,
) -> Tuple[int, Dict[int, float]]:
    """Established estimator 3: Senbabaoglu et al. (2014) PAC (min ambiguous co-association)."""
    Xc = sanitize_input(X)
    n = Xc.shape[0]
    hi = min(k_max, max(k_min, n - 2))
    rng = np.random.default_rng(seed)
    triu = np.triu_indices(n, k=1)

    pacs: Dict[int, float] = {}
    for k in range(k_min, hi + 1):
        num = np.zeros((n, n), dtype=np.float64)
        den = np.zeros((n, n), dtype=np.float64)
        for m in range(n_partitions):
            s = int(rng.integers(0, 1_000_000_000))
            sub_rng = np.random.default_rng(s)
            n_sub = max(k + 1, int(round(0.8 * n)))
            idx = np.sort(sub_rng.choice(n, size=min(n, n_sub), replace=False))
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            lbl_sub = KMeans(n_clusters=k, n_init=3, max_iter=80, random_state=s).fit_predict(Xc[idx])
            lbl_full = np.full(n, -1, dtype=int)
            lbl_full[idx] = lbl_sub
            A, M = coassociation_matrix(lbl_full, mask)
            num += A * M
            den += M
        H = np.divide(num, den + 1e-8)
        vals = H[triu]
        pac = float(np.mean((vals > u1) & (vals < u2)))
        # Mild complexity penalty to break near-ties at high K
        pacs[k] = pac + 0.005 * (k - k_min)
    best_k = min(pacs, key=lambda k: pacs[k])
    return int(best_k), pacs


def estimate_k_eigengap(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    n_partitions: int = 18,
    seed: int = 42,
) -> Tuple[int, Dict[int, float]]:
    """Established estimator 4: Consensus normalized-Laplacian eigengap (Race et al. 2014 style)."""
    Xc = sanitize_input(X)
    n = Xc.shape[0]
    hi = min(k_max, max(k_min, n - 2))
    rng = np.random.default_rng(seed)

    # Multi-K noise-aware consensus graph
    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros((n, n), dtype=np.float64)
    for m in range(n_partitions):
        k_m = int(rng.integers(k_min, hi + 1))
        s = int(rng.integers(0, 1_000_000_000))
        sub_rng = np.random.default_rng(s)
        n_sub = max(k_m + 1, int(round(0.85 * n)))
        idx = np.sort(sub_rng.choice(n, size=min(n, n_sub), replace=False))
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        lbl_sub = KMeans(n_clusters=k_m, n_init=3, max_iter=80, random_state=s).fit_predict(Xc[idx])
        lbl_full = np.full(n, -1, dtype=int)
        lbl_full[idx] = lbl_sub
        A, M = coassociation_matrix(lbl_full, mask)
        num += A * M
        den += M

    W = np.divide(num, den + 1e-8)
    np.fill_diagonal(W, 0.0)
    deg = np.maximum(W.sum(axis=1), 1e-8)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    L_sym = np.eye(n) - (d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :])
    evals = np.sort(np.real(np.linalg.eigvalsh(L_sym)))

    gaps: Dict[int, float] = {}
    for k in range(k_min, hi + 1):
        if k < len(evals):
            gaps[k] = float(evals[k] - evals[k - 1])
        else:
            gaps[k] = 0.0
    best_k = max(gaps, key=lambda k: gaps[k])
    return int(best_k), gaps


def estimate_k_nacc(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    n_partitions: int = 16,
    seed: int = 42,
) -> Tuple[int, Dict[int, Dict[str, float]]]:
    """Label-free K estimation for NACC combining feature-weighted separation and consensus sharpness.

    For each candidate K:
      1) Compute unsupervised feature prior W = 0.5*(DIVI + WinsorBC).
      2) Build noise-aware base partitions and error-aware consensus H_net(K).
      3) Score K via combined consensus sharpness (1 - PAC_weighted), feature-weighted
         Silhouette on consensus labels, and sample-stability mean, minus mild K complexity.
    """
    Xc = sanitize_input(X)
    n, p = Xc.shape
    hi = min(k_max, max(k_min, n - 2))

    w_divi = compute_divi_feature_gates(Xc)
    w_bc = compute_winsor_bc_gates(Xc)
    w_prior = 0.5 * (w_divi + w_bc)
    Xw = Xc * w_prior[None, :]
    triu = np.triu_indices(n, k=1)

    details: Dict[int, Dict[str, float]] = {}
    for k in range(k_min, hi + 1):
        parts = generate_noise_aware_base_partitions(
            Xc, n_clusters=k, n_partitions=n_partitions, seed=seed + 13 * k, feature_weights=w_prior
        )
        stab = compute_sample_stability(parts, n_clusters=k, seed=seed + 13 * k)
        cons = error_aware_consensus(Xc, parts, stab, n_clusters=k, alpha_dissim=0.5, seed=seed + 13 * k)
        lbl = cons["labels"]

        H_vals = cons["H_pos"][triu]
        pac = float(np.mean((H_vals > 0.10) & (H_vals < 0.90)))
        sharpness = float(cons["consensus_sharpness"])
        mean_stab = float(np.mean(stab["stability_scores"]))
        sil_w = float(silhouette_score(Xw, lbl)) if len(np.unique(lbl)) >= 2 else -1.0
        sil_norm = 0.5 * (sil_w + 1.0)

        # Penalize degenerate tiny clusters (< 3 samples) and excess K
        _, cnts = np.unique(lbl, return_counts=True)
        tiny_pen = 0.25 if (len(np.unique(lbl)) < k or int(cnts.min()) < 3) else 0.0
        score = 0.40 * (1.0 - pac) + 0.35 * sil_norm + 0.25 * mean_stab + 0.10 * sharpness - 0.015 * (k - k_min) - tiny_pen
        details[k] = {
            "score": float(score),
            "pac": pac,
            "sil_weighted": sil_w,
            "mean_stability": mean_stab,
            "sharpness": sharpness,
        }

    best_k = max(details, key=lambda k: details[k]["score"])
    return int(best_k), details


class NACC_EstK(ClusteringMethod):
    """NACC pipeline with automatic label-free K estimation (ignores oracle K when n_clusters <= 0 or estimate_k=True)."""

    name = "NACC_EstK"

    def __init__(
        self,
        k_min: int = 2,
        k_max: int = 10,
        n_partitions: int = 24,
        pop_size: int = 8,
        n_iters: int = 6,
        alpha_dissim: float = 0.50,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            k_min=k_min,
            k_max=k_max,
            n_partitions=n_partitions,
            pop_size=pop_size,
            n_iters=n_iters,
            alpha_dissim=alpha_dissim,
            **kwargs,
        )
        self.k_min = k_min
        self.k_max = k_max
        self.n_partitions = n_partitions
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.alpha_dissim = alpha_dissim

    def fit(self, X: np.ndarray, n_clusters: int = 0, seed: int = 42, **kwargs: Any) -> "NACC_EstK":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        k_est, k_details = estimate_k_nacc(Xc, k_min=self.k_min, k_max=self.k_max, n_partitions=16, seed=seed)
        inner = NACC(
            variant="V6",
            opt_mode="hybrid",
            n_partitions=self.n_partitions,
            pop_size=self.pop_size,
            n_iters=self.n_iters,
            alpha_dissim=self.alpha_dissim,
        ).fit(Xc, n_clusters=k_est, seed=seed)

        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.labels_ = inner.predict_labels()
        rel = dict(inner.get_reliability())
        rel["estimated_k"] = int(k_est)
        rel["k_estimation_details"] = k_details
        rel["runtime_sec"] = self.runtime_sec_
        self.reliability_ = rel
        return self
