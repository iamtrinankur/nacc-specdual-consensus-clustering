"""Main NACC pipeline supporting ablation variants V1-V6 and GA/PSO optimization modes."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple
import numpy as np
from sklearn.cluster import KMeans

from src.base import ClusteringMethod
from src.nacc.base_clustering import generate_noise_aware_base_partitions
from src.nacc.consensus import error_aware_consensus
from src.nacc.feature_opt import optimize_features
from src.nacc.reliability import compute_cluster_reliability_fingerprint
from src.nacc.stability import compute_sample_stability
from src.utils import sanitize_input


class NACC(ClusteringMethod):
    """Noise-Aware Consensus Clustering (NACC) and ablation variants V1-V6.

    Variants (per docs/nacc_spec.md D13):
      - ``V1``: Conventional single-run K-means clustering
      - ``V2``: Noise-aware base clustering + uniform consensus
      - ``V3``: Noise-aware base clustering + GA/PSO feature optimization + uniform consensus
      - ``V4``: V3 + sample stability (Core/Halo/Uncertain R_m)
      - ``V5``: V3 + partition error weights w_m + dissimilarity D_H (without R_m)
      - ``V6``: Full NACC (noise-aware base + GA/PSO + sample stability R_m + w_m + D_H + reliability profile)
    """

    def __init__(
        self,
        variant: str = "V6",
        opt_mode: str = "hybrid",
        n_partitions: int = 24,
        lambdas: Tuple[float, float, float, float] = (0.40, 0.25, 0.25, 0.10),
        pop_size: int = 12,
        n_iters: int = 10,
        alpha_dissim: float = 0.5,
        compute_fingerprint: bool = False,
        fingerprint_levels: Tuple[float, ...] = (0.2, 0.4, 0.6, 0.8),
        **kwargs: Any,
    ) -> None:
        super().__init__(
            variant=variant,
            opt_mode=opt_mode,
            n_partitions=n_partitions,
            lambdas=lambdas,
            pop_size=pop_size,
            n_iters=n_iters,
            alpha_dissim=alpha_dissim,
            compute_fingerprint=compute_fingerprint,
            **kwargs,
        )
        self.variant = variant.upper()
        self.opt_mode = opt_mode
        self.n_partitions = n_partitions
        self.lambdas = lambdas
        self.pop_size = pop_size
        self.n_iters = n_iters
        self.alpha_dissim = alpha_dissim
        self.compute_fingerprint = compute_fingerprint
        self.fingerprint_levels = fingerprint_levels
        self.name = f"NACC_{self.variant}_{self.opt_mode}" if self.variant in ("V3", "V4", "V5", "V6") else f"NACC_{self.variant}"

    def _fit_core(self, X: np.ndarray, n_clusters: int, seed: int, allow_fp: bool) -> Dict[str, Any]:
        X_clean = sanitize_input(X)
        n, p = X_clean.shape
        k = min(max(2, n_clusters), n)

        if self.variant == "V1":
            km = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = km.fit_predict(X_clean).astype(int)
            return {
                "labels": labels,
                "feature_weights": np.ones(p, dtype=np.float64),
                "stability_scores": np.ones(n, dtype=np.float64),
                "groups": np.full(n, "Core", dtype=object),
                "group_proportions": {"Core": 1.0, "Halo": 0.0, "Uncertain": 0.0},
            }

        use_opt = self.variant in ("V3", "V4", "V5", "V6")
        use_sample_stab = self.variant in ("V4", "V6")
        use_error_w = self.variant in ("V5", "V6")
        alpha = self.alpha_dissim if self.variant in ("V5", "V6") else 0.0

        if use_opt:
            # Stage 1: initial prior partitions (fast lightweight probe)
            _ = generate_noise_aware_base_partitions(
                X_clean, n_clusters=k, n_partitions=max(6, self.n_partitions // 4), seed=seed
            )
            # Stage 2: GA/PSO feature optimization under repeated perturbations
            w_feat, opt_info = optimize_features(
                X_clean,
                n_clusters=k,
                mode=self.opt_mode,
                seed=seed,
                lambdas=self.lambdas,
                pop_size=self.pop_size,
                n_iters=self.n_iters,
            )
        else:
            w_feat = np.ones(p, dtype=np.float64)
            opt_info = {"mode": "none"}

        # Stage 3: Noise-aware base clustering on optimized representation
        partitions = generate_noise_aware_base_partitions(
            X_clean,
            n_clusters=k,
            n_partitions=self.n_partitions,
            seed=seed + 17,
            feature_weights=w_feat,
        )

        # Stage 4: Sample stability & Core/Halo/Uncertain modeling
        stab = compute_sample_stability(partitions, n_clusters=k, seed=seed)

        # Stage 5: Error-aware & dissimilarity-aware consensus
        cons = error_aware_consensus(
            X_clean,
            partitions,
            stab,
            n_clusters=k,
            use_sample_stability=use_sample_stab,
            use_error_weights=use_error_w,
            alpha_dissim=alpha,
            seed=seed,
        )

        result: Dict[str, Any] = {
            "labels": cons["labels"],
            "H_pos": cons["H_pos"],
            "D_H": cons["D_H"],
            "H_net": cons["H_net"],
            "partition_weights": cons["partition_weights"],
            "consensus_sharpness": cons["consensus_sharpness"],
            "feature_weights": w_feat,
            "opt_info": opt_info,
            "stability_scores": stab["stability_scores"],
            "entropy": stab["entropy"],
            "groups": stab["groups"],
            "group_counts": stab["group_counts"],
            "group_proportions": stab["group_proportions"],
        }

        if allow_fp and self.compute_fingerprint and self.variant == "V6":
            # Use lightweight V6 probe without nested fingerprint recursion
            fp = compute_cluster_reliability_fingerprint(
                X_clean,
                cons["labels"],
                n_clusters=k,
                fit_predict_fn=lambda Xp, kc, sd: self._fit_core(Xp, kc, sd, allow_fp=False),
                levels=self.fingerprint_levels,
                seed=seed,
            )
            result["reliability_fingerprint"] = fp

        return result

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "NACC":
        t0 = time.perf_counter()
        res = self._fit_core(X, n_clusters=n_clusters, seed=seed, allow_fp=True)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.labels_ = res.pop("labels")
        res["runtime_sec"] = self.runtime_sec_
        self.reliability_ = res
        return self
