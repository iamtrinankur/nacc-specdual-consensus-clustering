"""Classical single-run and ensemble clustering baselines."""

from __future__ import annotations

import time
from typing import Any, List
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.mixture import GaussianMixture

from src.base import ClusteringMethod
from src.utils import coassociation_matrix, extract_clusters_from_consensus, sanitize_input


def _generate_standard_base_partitions(
    X: np.ndarray,
    n_clusters: int,
    n_partitions: int = 20,
    seed: int = 42,
    subsample_rate: float = 0.85,
) -> List[tuple[np.ndarray, np.ndarray]]:
    """Standard homogeneous k-means subsampling ensemble (Monti 2003 / Fred & Jain 2005)."""
    n = X.shape[0]
    k = min(max(2, n_clusters), n)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_partitions):
        s = int(rng.integers(0, 1_000_000_000))
        sub_rng = np.random.default_rng(s)
        if subsample_rate < 1.0 and n > 12:
            n_sub = max(k + 1, int(round(subsample_rate * n)))
            idx = np.sort(sub_rng.choice(n, size=min(n, n_sub), replace=False))
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
        else:
            idx = np.arange(n)
            mask = np.ones(n, dtype=bool)
        sub_lbl = KMeans(n_clusters=k, n_init=3, max_iter=120, random_state=s).fit_predict(X[idx])
        full_lbl = np.full(n, -1, dtype=int)
        full_lbl[idx] = sub_lbl
        out.append((full_lbl, mask))
    return out


class KMeansBaseline(ClusteringMethod):
    name = "KMeans"

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "KMeansBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        k = min(max(2, n_clusters), Xc.shape[0])
        self.labels_ = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xc).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"runtime_sec": self.runtime_sec_}
        return self


class HierarchicalBaseline(ClusteringMethod):
    name = "Hierarchical_Ward"

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "HierarchicalBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        k = min(max(2, n_clusters), Xc.shape[0])
        self.labels_ = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xc).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"runtime_sec": self.runtime_sec_}
        return self


class SpectralBaseline(ClusteringMethod):
    name = "Spectral"

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "SpectralBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n, p = Xc.shape
        k = min(max(2, n_clusters), n)
        try:
            n_nb = min(10, max(2, n - 1))
            sc = SpectralClustering(
                n_clusters=k, affinity="nearest_neighbors", n_neighbors=n_nb, random_state=seed, n_init=10
            )
            self.labels_ = sc.fit_predict(Xc).astype(int)
        except Exception:
            aff = rbf_kernel(Xc, gamma=1.0 / max(1, p))
            sc = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=seed)
            self.labels_ = sc.fit_predict(aff).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"runtime_sec": self.runtime_sec_}
        return self


class GMMBaseline(ClusteringMethod):
    name = "GMM"

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "GMMBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n, p = Xc.shape
        k = min(max(2, n_clusters), n)
        gmm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-4, n_init=3, random_state=seed)
        self.labels_ = gmm.fit_predict(Xc).astype(int)
        probs = gmm.predict_proba(Xc)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "stability_scores": probs.max(axis=1),
            "runtime_sec": self.runtime_sec_,
        }
        return self


class StandardConsensusBaseline(ClusteringMethod):
    name = "StdConsensus_EAC"

    def __init__(self, n_partitions: int = 20, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, **kwargs)
        self.n_partitions = n_partitions

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "StandardConsensusBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        parts = _generate_standard_base_partitions(Xc, n_clusters, self.n_partitions, seed)
        num = np.zeros((n, n), dtype=np.float64)
        den = np.zeros((n, n), dtype=np.float64)
        for lbl, mask in parts:
            A, M = coassociation_matrix(lbl, mask)
            num += A * M
            den += M
        H = np.divide(num, den + 1e-8)
        np.fill_diagonal(H, 1.0)
        self.labels_ = extract_clusters_from_consensus(H, n_clusters=n_clusters, seed=seed, method="agglomerative")
        self.runtime_sec_ = float(time.perf_counter() - t0)
        triu = np.triu_indices(n, k=1)
        sharp = float(np.mean(4.0 * ((H[triu] - 0.5) ** 2)))
        self.reliability_ = {"H_pos": H, "consensus_sharpness": sharp, "runtime_sec": self.runtime_sec_}
        return self


class CSPABaseline(ClusteringMethod):
    """Strehl & Ghosh (2002) Cluster-based Similarity Partitioning Algorithm (CSPA)."""

    name = "Ensemble_CSPA"

    def __init__(self, n_partitions: int = 20, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, **kwargs)
        self.n_partitions = n_partitions

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "CSPABaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        parts = _generate_standard_base_partitions(Xc, n_clusters, self.n_partitions, seed, subsample_rate=1.0)
        H = np.zeros((n, n), dtype=np.float64)
        for lbl, mask in parts:
            A, _ = coassociation_matrix(lbl, mask)
            H += A
        H /= len(parts)
        self.labels_ = extract_clusters_from_consensus(H, n_clusters=n_clusters, seed=seed, method="spectral")
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"H_pos": H, "runtime_sec": self.runtime_sec_}
        return self


class MCLABaseline(ClusteringMethod):
    """Strehl & Ghosh (2002) Meta-CLustering Algorithm (MCLA) using hyperedge Jaccard clustering."""

    name = "Ensemble_MCLA"

    def __init__(self, n_partitions: int = 20, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, **kwargs)
        self.n_partitions = n_partitions

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "MCLABaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        k = min(max(2, n_clusters), n)
        parts = _generate_standard_base_partitions(Xc, k, self.n_partitions, seed, subsample_rate=1.0)

        # Build binary sample-by-hyperedge matrix B (n x total_clusters)
        hyperedges = []
        for lbl, _ in parts:
            for c in np.unique(lbl):
                if c >= 0:
                    hyperedges.append((lbl == c).astype(np.float64))
        B = np.column_stack(hyperedges)  # (n, H_total)
        # Jaccard similarity among hyperedges
        inter = B.T @ B
        sizes = B.sum(axis=0)
        union = sizes[:, None] + sizes[None, :] - inter
        J = np.divide(inter, np.maximum(union, 1e-8))
        np.fill_diagonal(J, 1.0)

        meta_labels = extract_clusters_from_consensus(J, n_clusters=k, seed=seed, method="spectral")
        # Soft sample-to-metacluster association
        scores = np.zeros((n, k), dtype=np.float64)
        for mc in range(k):
            cols = np.where(meta_labels == mc)[0]
            if len(cols) > 0:
                scores[:, mc] = B[:, cols].mean(axis=1)
        self.labels_ = np.argmax(scores, axis=1).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        row_sums = np.maximum(scores.sum(axis=1), 1e-8)
        self.reliability_ = {"stability_scores": scores.max(axis=1) / row_sums, "runtime_sec": self.runtime_sec_}
        return self
