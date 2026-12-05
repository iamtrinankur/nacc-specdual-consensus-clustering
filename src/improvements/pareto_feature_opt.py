"""Gap G6: Multimodal statistical priors & Pareto multi-objective feature consensus."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple
import numpy as np
from sklearn.cluster import KMeans

from src.base import ClusteringMethod
from src.nacc.base_clustering import compute_divi_feature_gates, generate_noise_aware_base_partitions
from src.nacc.consensus import error_aware_consensus
from src.nacc.feature_opt import evaluate_feature_objective
from src.nacc.stability import compute_sample_stability
from src.utils import sanitize_input


def _sigmoid_gates(scores: np.ndarray, floor: float = 0.05) -> np.ndarray:
    std = float(np.std(scores))
    z = (scores - np.median(scores)) / (std + 1e-8)
    g = 1.0 / (1.0 + np.exp(-np.clip(z, -6.0, 6.0)))
    return np.clip(g, floor, 1.0)


def compute_winsor_bc_gates(X: np.ndarray) -> np.ndarray:
    """Compute winsorized Bimodality Coefficient feature gates in [0.05, 1.0]."""
    n = X.shape[0]
    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med), axis=0) + 1e-8
    zc = np.clip((X - med) / mad, -3.5, 3.5)
    zc = (zc - zc.mean(axis=0)) / (zc.std(axis=0) + 1e-8)
    skew = np.mean(zc ** 3, axis=0)
    kurt_excess = np.mean(zc ** 4, axis=0) - 3.0
    denom = kurt_excess + 3.0 * ((n - 1) ** 2) / max(1, (n - 2) * (n - 3))
    bc = (skew ** 2 + 1.0) / np.maximum(denom, 1e-6)
    return _sigmoid_gates(bc)


def compute_otsu_1d_gates(X: np.ndarray) -> np.ndarray:
    """Compute 1D optimal two-group variance ratio (Otsu) feature gates in [0.05, 1.0]."""
    n, p = X.shape
    out = np.zeros(p, dtype=np.float64)
    min_s = max(3, int(0.08 * n))
    if n <= 2 * min_s:
        return np.ones(p, dtype=np.float64)

    for j in range(p):
        col = np.sort(X[:, j])
        tot_var = float(np.var(col)) + 1e-8
        csum = np.cumsum(col)
        total = csum[-1]
        best = 0.0
        for s in range(min_s, n - min_s):
            m1 = csum[s - 1] / s
            m2 = (total - csum[s - 1]) / (n - s)
            bv = (s / n) * (1.0 - s / n) * ((m1 - m2) ** 2)
            if bv > best:
                best = bv
        out[j] = best / tot_var
    return _sigmoid_gates(out)


def pareto_nondominated_indices(objs: np.ndarray) -> List[int]:
    """Return indices on the non-dominated Pareto front (maximizing all columns)."""
    m = len(objs)
    nd: List[int] = []
    for i in range(m):
        dominated = False
        for j in range(m):
            if i != j and np.all(objs[j] >= objs[i]) and np.any(objs[j] > objs[i]):
                dominated = True
                break
        if not dominated:
            nd.append(i)
    return nd if nd else [0]


class NACC_G6_Pareto(ClusteringMethod):
    """Pareto Multi-Prior NACC replacing univariate DIVI + scalarized F(W) optimization."""

    name = "NACC_G6_Pareto"

    def __init__(
        self,
        n_partitions: int = 24,
        alpha_dissim: float = 0.5,
        max_opt_features: int = 300,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            n_partitions=n_partitions,
            alpha_dissim=alpha_dissim,
            max_opt_features=max_opt_features,
            **kwargs,
        )
        self.n_partitions = n_partitions
        self.alpha_dissim = alpha_dissim
        self.max_opt_features = max_opt_features

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC_G6_Pareto":
        t0 = time.perf_counter()
        X_clean = sanitize_input(X)
        n, p = X_clean.shape
        k = min(max(2, n_clusters), n)
        rng = np.random.default_rng(seed)

        w_divi = compute_divi_feature_gates(X_clean)
        w_bc = compute_winsor_bc_gates(X_clean)
        w_otsu = compute_otsu_1d_gates(X_clean)

        # Complementary high-D screening: union-style max across normalized priors
        if p > self.max_opt_features:
            joint_rank = np.maximum.reduce([
                w_divi / (np.max(w_divi) + 1e-8),
                w_bc / (np.max(w_bc) + 1e-8),
                w_otsu / (np.max(w_otsu) + 1e-8),
            ])
            active_idx = np.sort(np.argsort(joint_rank)[::-1][: self.max_opt_features])
        else:
            active_idx = np.arange(p)

        def expand_weights(w_act: np.ndarray) -> np.ndarray:
            full = np.full(p, 0.02, dtype=np.float64)
            full[active_idx] = np.clip(w_act, 0.02, 1.0)
            return full

        w_d = expand_weights(w_divi[active_idx])
        w_b = expand_weights(w_bc[active_idx])
        w_o = expand_weights(w_otsu[active_idx])
        priors: List[np.ndarray] = [w_d, w_b, w_o, 0.5 * (w_d + w_b)]
        if p > 80:
            # Sparse sharpened multimodal candidates only when p is genuinely high-dimensional
            q85_b = np.where(w_bc >= np.quantile(w_bc, 0.85), w_bc, 0.02)
            q90_b = np.where(w_bc >= np.quantile(w_bc, 0.90), w_bc, 0.02)
            priors.append(expand_weights(q85_b[active_idx]))
            priors.append(expand_weights(q90_b[active_idx]))

        X_act = X_clean[:, active_idx]
        pert_views = [
            X_act + rng.normal(0.0, 0.15 + 0.05 * r, size=X_act.shape) for r in range(3)
        ]
        clean_lbl = KMeans(n_clusters=k, n_init=3, max_iter=50, random_state=seed).fit_predict(X_act)

        objs = []
        for w in priors:
            _, comp = evaluate_feature_objective(X_act, w[active_idx], k, pert_views, clean_lbl)
            cov_target = 0.15 if p > 80 else 0.45
            objs.append([
                comp["stability"],
                comp["separation"],
                1.0 - comp["noise_sensitivity"],
                -abs(comp["complexity"] - cov_target),
            ])
        objs_arr = np.asarray(objs, dtype=np.float64)
        nd_idx = pareto_nondominated_indices(objs_arr)

        # Distribute base clustering views evenly across the Pareto non-dominated feature weights
        partitions: List[Dict[str, Any]] = []
        per_p = max(4, self.n_partitions // len(nd_idx))
        for offset, pi in enumerate(nd_idx):
            partitions.extend(
                generate_noise_aware_base_partitions(
                    X_clean,
                    n_clusters=k,
                    n_partitions=per_p,
                    seed=seed + 17 + 13 * offset,
                    feature_weights=priors[pi],
                )
            )
        partitions = partitions[: self.n_partitions]

        stab = compute_sample_stability(partitions, n_clusters=k, seed=seed)
        cons = error_aware_consensus(
            X_clean,
            partitions,
            stab,
            n_clusters=k,
            use_sample_stability=True,
            use_error_weights=True,
            alpha_dissim=self.alpha_dissim,
            seed=seed,
        )

        # Knee-averaged feature weight across Pareto front
        w_pareto = np.mean(np.vstack([priors[i] for i in nd_idx]), axis=0)

        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.labels_ = cons["labels"]
        self.reliability_ = {
            "H_pos": cons["H_pos"],
            "D_H": cons["D_H"],
            "H_net": cons["H_net"],
            "partition_weights": cons["partition_weights"],
            "consensus_sharpness": cons["consensus_sharpness"],
            "feature_weights": w_pareto,
            "pareto_front_indices": nd_idx,
            "stability_scores": stab["stability_scores"],
            "entropy": stab["entropy"],
            "groups": stab["groups"],
            "group_counts": stab["group_counts"],
            "group_proportions": stab["group_proportions"],
            "runtime_sec": self.runtime_sec_,
        }
        return self
