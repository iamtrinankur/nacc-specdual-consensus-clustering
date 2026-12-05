"""Central registry of all classical, literature, NACC ablation, and feature-selection methods."""

from __future__ import annotations

from typing import Any, Dict, List
from src.base import ClusteringMethod
from src.baselines import (
    CSPABaseline,
    DIVIGatingBaseline,
    GMM3WDCEBaseline,
    GMMBaseline,
    GPECBaseline,
    HierarchicalBaseline,
    KMeansBaseline,
    LWECBaseline,
    MCLABaseline,
    SCMaxBaseline,
    SDGCABaseline,
    SPECBaseline,
    SpectralBaseline,
    StandardConsensusBaseline,
)
from src.nacc import NACC


def build_all_methods(cfg: Dict[str, Any]) -> List[tuple[str, ClusteringMethod]]:
    nc = cfg.get("nacc", {})
    n_part = int(nc.get("n_partitions", 24))
    pop_size = int(nc.get("pop_size", 10))
    n_iters = int(nc.get("n_iters", 8))
    lambdas = tuple(float(x) for x in nc.get("lambdas", (0.40, 0.25, 0.25, 0.10)))
    alpha = float(nc.get("alpha_dissim", 0.50))

    methods: List[tuple[str, ClusteringMethod]] = [
        # Classical baselines (7)
        ("classical", KMeansBaseline()),
        ("classical", HierarchicalBaseline()),
        ("classical", SpectralBaseline()),
        ("classical", GMMBaseline()),
        ("classical", StandardConsensusBaseline(n_partitions=20)),
        ("classical", CSPABaseline(n_partitions=20)),
        ("classical", MCLABaseline(n_partitions=20)),
        # Phase 2 Literature methods (7)
        ("literature", LWECBaseline(n_partitions=20)),
        ("literature", SDGCABaseline(n_partitions=20)),
        ("literature", GPECBaseline(n_partitions=20)),
        ("literature", SCMaxBaseline()),
        ("literature", DIVIGatingBaseline()),
        ("literature", GMM3WDCEBaseline(n_partitions=20)),
        ("literature", SPECBaseline(n_partitions=20)),
        # NACC Ablations V1-V6 (6)
        ("nacc_ablation", NACC(variant="V1")),
        ("nacc_ablation", NACC(variant="V2", n_partitions=n_part)),
        ("nacc_ablation", NACC(variant="V3", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, lambdas=lambdas)),
        ("nacc_ablation", NACC(variant="V4", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, lambdas=lambdas)),
        ("nacc_ablation", NACC(variant="V5", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, lambdas=lambdas, alpha_dissim=alpha)),
        ("nacc_ablation", NACC(variant="V6", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, lambdas=lambdas, alpha_dissim=alpha)),
        # Feature-selection comparators on V6 (3)
        ("feat_opt_cmp", NACC(variant="V6", opt_mode="ga", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, lambdas=lambdas, alpha_dissim=alpha)),
        ("feat_opt_cmp", NACC(variant="V6", opt_mode="pso", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, lambdas=lambdas, alpha_dissim=alpha)),
        ("feat_opt_cmp", NACC(variant="V6", opt_mode="filter", n_partitions=n_part, lambdas=lambdas, alpha_dissim=alpha)),
    ]
    return methods


def build_robustness_methods(cfg: Dict[str, Any]) -> List[tuple[str, ClusteringMethod]]:
    nc = cfg.get("nacc", {})
    rc = cfg.get("robustness", {})
    n_part = int(nc.get("n_partitions", 20))
    pop_size = int(rc.get("nacc_pop_size", nc.get("pop_size", 6)))
    n_iters = int(rc.get("nacc_n_iters", nc.get("n_iters", 4)))
    lambdas = tuple(float(x) for x in nc.get("lambdas", (0.40, 0.25, 0.25, 0.10)))
    alpha = float(nc.get("alpha_dissim", 0.50))

    return [
        ("classical", KMeansBaseline()),
        ("classical", StandardConsensusBaseline(n_partitions=20)),
        ("literature", SDGCABaseline(n_partitions=20)),
        ("literature", DIVIGatingBaseline()),
        ("literature", GMM3WDCEBaseline(n_partitions=20)),
        ("literature", SPECBaseline(n_partitions=20)),
        ("nacc_ablation", NACC(variant="V2", n_partitions=n_part)),
        ("nacc_ablation", NACC(variant="V6", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, lambdas=lambdas, alpha_dissim=alpha)),
    ]
