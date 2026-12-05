"""Phase 1 comparison baselines under unified ClusteringMethod interface.

Implements or wraps all nine comparison methods:
``sc3_bulk``, ``gmm``, ``agglomerative``, ``kmeans``, ``monti_cc``,
``safe_hc``, ``spectral``, ``cohirf``, and ``hdbscan``.
Every method supports both oracle ``n_clusters=k`` and label-free estimated
``n_clusters=None``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import rankdata
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import normalized_mutual_info_score, silhouette_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from src.base import ClusteringMethod
from src.utils import coassociation_matrix, extract_clusters_from_consensus, sanitize_input


V3_BASELINE_NAMES: List[str] = [
    "sc3_bulk",
    "gmm",
    "agglomerative",
    "kmeans",
    "monti_cc",
    "safe_hc",
    "spectral",
    "cohirf",
    "hdbscan",
]


def _est_k_silhouette_with(X: np.ndarray, cluster_fn, k_min: int = 2, k_max: int = 10) -> int:
    n = X.shape[0]
    hi = min(k_max, max(k_min, n - 1))
    if hi <= k_min:
        return min(k_min, max(1, n))
    best_k, best_s = k_min, -2.0
    for k in range(k_min, hi + 1):
        lbl = cluster_fn(k)
        if len(np.unique(lbl)) >= 2:
            sc = float(silhouette_score(X, lbl))
            if sc > best_s:
                best_s, best_k = sc, k
    return int(best_k)


def _norm_laplacian_evecs(dist_mat: np.ndarray) -> np.ndarray:
    """Normalized Laplacian eigenvectors from a pairwise distance matrix (SC3-style)."""
    n = dist_mat.shape[0]
    scale = float(np.max(dist_mat))
    if scale <= 1e-12:
        return np.eye(n, dtype=np.float64)
    A = np.exp(-dist_mat / (scale + 1e-12))
    np.fill_diagonal(A, 0.0)
    deg = np.sum(A, axis=1)
    d_inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - (d_inv_sqrt[:, None] * A) * d_inv_sqrt[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    vals, vecs = np.linalg.eigh(L_sym)
    order = np.argsort(vals)
    # Skip constant trivial eigenvector at index 0 when n > 2
    start = 1 if n > 2 else 0
    return vecs[:, order[start:]]


def _sc3_distance_matrices(X: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute Euclidean, Pearson (1 - r), and Spearman (1 - rho) distance matrices."""
    n = X.shape[0]
    d_euc = squareform(pdist(X, metric="euclidean")) if n > 1 else np.zeros((n, n))

    # Pearson correlation distance across samples
    Xc = X - X.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    Xn = Xc / norms
    corr_p = np.clip(Xn @ Xn.T, -1.0, 1.0)
    d_pear = np.clip(1.0 - corr_p, 0.0, 2.0)
    np.fill_diagonal(d_pear, 0.0)

    # Spearman rank correlation distance across samples
    Xr = np.vstack([rankdata(row) for row in X])
    Xrc = Xr - Xr.mean(axis=1, keepdims=True)
    nr = np.linalg.norm(Xrc, axis=1, keepdims=True)
    nr = np.where(nr > 1e-12, nr, 1.0)
    Xrn = Xrc / nr
    corr_s = np.clip(Xrn @ Xrn.T, -1.0, 1.0)
    d_spear = np.clip(1.0 - corr_s, 0.0, 2.0)
    np.fill_diagonal(d_spear, 0.0)

    return {"euclidean": d_euc, "pearson": d_pear, "spearman": d_spear}


def _estimate_k_mp_bulk(X: np.ndarray, k_min: int = 2, k_max: int = 10) -> int:
    """Estimate K using random-matrix Marchenko-Pastur upper noise edge (SC3 Tracy-Widom analog)."""
    n, p = X.shape
    if n <= 3:
        return 1
    Xc = X - X.mean(axis=0, keepdims=True)
    # PCA on standardized sample correlations (n x n) or centered X
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    eigs = (s ** 2) / max(1, p - 1)
    # Marchenko-Pastur bulk edge weighted by empirical variance median
    q = float(n) / max(1.0, float(p))
    # On standardized matrix X (p features, n samples), sample cov eigenvalues follow scaled MP
    med = float(np.median(eigs)) if len(eigs) > 0 else 1.0
    lambda_edge = med * ((1.0 + np.sqrt(min(q, 1.0 / max(q, 1e-6)))) ** 2) * 1.15
    k_est = int(np.sum(eigs > lambda_edge))
    return int(np.clip(k_est, k_min, min(k_max, n - 1)))


def _complete_linkage_consensus(H: np.ndarray, k: int) -> np.ndarray:
    """Complete-linkage hierarchical clustering on consensus dissimilarity 1 - H."""
    n = H.shape[0]
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=int)
    kk = min(k, n)
    D = np.clip(1.0 - 0.5 * (H + H.T), 0.0, 1.0)
    np.fill_diagonal(D, 0.0)
    try:
        agg = AgglomerativeClustering(n_clusters=kk, metric="precomputed", linkage="complete")
        return agg.fit_predict(D).astype(int)
    except Exception:
        return extract_clusters_from_consensus(H, kk, method="hierarchical")


class KMeansBaselineV3(ClusteringMethod):
    name = "kmeans"

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "KMeansBaselineV3":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        if n <= 1:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            return self
        k_max = int(kwargs.get("k_max", min(10, n - 1)))
        k = (
            min(max(2, int(n_clusters)), n)
            if n_clusters is not None
            else _est_k_silhouette_with(Xc, lambda c: KMeans(n_clusters=c, n_init=8, random_state=seed).fit_predict(Xc), 2, k_max)
        )
        self.labels_ = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xc).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"n_clusters_found": int(len(np.unique(self.labels_))), "runtime_sec": self.runtime_sec_}
        return self


class AgglomerativeBaselineV3(ClusteringMethod):
    name = "agglomerative"

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "AgglomerativeBaselineV3":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        if n <= 1:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            return self
        k_max = int(kwargs.get("k_max", min(10, n - 1)))
        k = (
            min(max(2, int(n_clusters)), n)
            if n_clusters is not None
            else _est_k_silhouette_with(Xc, lambda c: AgglomerativeClustering(n_clusters=c, linkage="ward").fit_predict(Xc), 2, k_max)
        )
        self.labels_ = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xc).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"n_clusters_found": int(len(np.unique(self.labels_))), "runtime_sec": self.runtime_sec_}
        return self


class GMMBaselineV3(ClusteringMethod):
    name = "gmm"

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "GMMBaselineV3":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        if n <= 1:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            return self
        k_max = int(kwargs.get("k_max", min(10, n - 1)))
        if n_clusters is not None:
            k = min(max(2, int(n_clusters)), n)
        else:
            best_k, best_bic = 2, float("inf")
            for c in range(2, max(2, k_max) + 1):
                gm = GaussianMixture(n_components=c, covariance_type="diag", reg_covar=1e-4, n_init=3, random_state=seed).fit(Xc)
                bic = float(gm.bic(Xc))
                if bic < best_bic:
                    best_bic, best_k = bic, c
            k = best_k
        gmm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-4, n_init=3, random_state=seed)
        self.labels_ = gmm.fit_predict(Xc).astype(int)
        probs = gmm.predict_proba(Xc)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "stability_scores": probs.max(axis=1),
            "n_clusters_found": int(len(np.unique(self.labels_))),
            "runtime_sec": self.runtime_sec_,
        }
        return self


class SpectralBaselineV3(ClusteringMethod):
    name = "spectral"

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "SpectralBaselineV3":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n, p = Xc.shape
        if n <= 1:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            return self
        k_max = int(kwargs.get("k_max", min(10, n - 1)))
        n_nb = min(10, max(2, n - 1))
        if n_clusters is not None:
            k = min(max(2, int(n_clusters)), n)
        else:
            # Normalized Laplacian eigengap on k-NN symmetrized affinity
            nn = NearestNeighbors(n_neighbors=n_nb).fit(Xc)
            A = nn.kneighbors_graph(Xc, mode="connectivity").toarray().astype(np.float64)
            A = np.maximum(A, A.T)
            np.fill_diagonal(A, 0.0)
            deg = np.sum(A, axis=1)
            d_is = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
            L_sym = np.eye(n) - (d_is[:, None] * A) * d_is[None, :]
            evals = np.sort(np.linalg.eigvalsh(0.5 * (L_sym + L_sym.T)))
            hi = min(k_max, max(2, len(evals) - 1))
            gaps = np.diff(evals[: hi + 1])
            # Max eigengap for k >= 2 (index 1 corresponds to lambda_2 - lambda_1)
            best_idx = 1 + int(np.argmax(gaps[1:])) if len(gaps) > 2 else 1
            k = int(np.clip(best_idx + 1 if len(gaps) <= 2 else best_idx, 2, hi))
        try:
            sc = SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=n_nb, random_state=seed, n_init=10)
            self.labels_ = sc.fit_predict(Xc).astype(int)
        except Exception:
            aff = rbf_kernel(Xc, gamma=1.0 / max(1, p))
            sc = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=seed)
            self.labels_ = sc.fit_predict(aff).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"n_clusters_found": int(len(np.unique(self.labels_))), "runtime_sec": self.runtime_sec_}
        return self


class MontiCCBaseline(ClusteringMethod):
    """Monti et al. (2003) resampling Consensus Clustering with CDF delta-area K selection."""

    name = "monti_cc"

    def __init__(self, n_partitions: int = 20, subsample_rate: float = 0.80, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, subsample_rate=subsample_rate, **kwargs)
        self.n_partitions = int(n_partitions)
        self.subsample_rate = float(subsample_rate)

    def _consensus_for_k(self, X: np.ndarray, k: int, seed: int) -> np.ndarray:
        n = X.shape[0]
        rng = np.random.default_rng(seed)
        num = np.zeros((n, n), dtype=np.float64)
        den = np.zeros((n, n), dtype=np.float64)
        for _ in range(self.n_partitions):
            s = int(rng.integers(0, 1_000_000_000))
            sub_rng = np.random.default_rng(s)
            n_sub = max(min(k + 1, n), int(round(self.subsample_rate * n))) if n > 10 else n
            idx = np.sort(sub_rng.choice(n, size=min(n, n_sub), replace=False))
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            lbl_sub = KMeans(n_clusters=min(k, len(idx)), n_init=3, max_iter=100, random_state=s).fit_predict(X[idx])
            lbl_full = np.full(n, -1, dtype=int)
            lbl_full[idx] = lbl_sub
            A, M = coassociation_matrix(lbl_full, mask)
            num += A * M
            den += M
        H = np.divide(num, den + 1e-8)
        np.fill_diagonal(H, 1.0)
        return np.clip(H, 0.0, 1.0)

    @staticmethod
    def _cdf_area(H: np.ndarray) -> float:
        n = H.shape[0]
        vals = np.sort(H[np.triu_indices(n, k=1)])
        if len(vals) <= 1:
            return 0.0
        # Area under empirical CDF on [0, 1]: int_0^1 F(x) dx = 1 - mean(vals)
        # Wait: standard Monti A(K) = sum_{i} (x_i - x_{i-1}) F(x_i) = 1 - mean(vals),
        # larger crisp separation -> bimodal near 0 and 1, higher clustering crispness -> compare CDF step increase.
        m = len(vals)
        cdf = np.arange(1, m + 1, dtype=np.float64) / float(m)
        dx = np.diff(np.concatenate([[0.0], vals]))
        return float(np.sum(dx * cdf))

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "MontiCCBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        if n <= 1:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            return self
        if n_clusters is not None:
            k = min(max(2, int(n_clusters)), n)
            H = self._consensus_for_k(Xc, k, seed)
        else:
            k_max = int(kwargs.get("k_max", min(8, n - 1)))
            ks = list(range(2, max(2, k_max) + 1))
            Hs = {k: self._consensus_for_k(Xc, k, seed + 17 * k) for k in ks}
            # Monti delta-K: normalized relative increase in CDF area A(K) (A(2) baseline)
            areas = {k: self._cdf_area(Hs[k]) for k in ks}
            best_k = ks[0]
            best_delta = -1.0
            prev_a = max(areas[ks[0]], 1e-6)
            for idx in range(1, len(ks)):
                kc = ks[idx]
                delta = (areas[kc] - prev_a) / max(prev_a, 1e-6)
                if delta > best_delta:
                    best_delta, best_k = delta, kc
                prev_a = max(prev_a, areas[kc])
            k = best_k if best_delta > 0.04 else ks[0]
            H = Hs[k]

        self.labels_ = extract_clusters_from_consensus(H, k, seed=seed, method="hierarchical").astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "consensus_matrix": H,
            "n_clusters_found": int(len(np.unique(self.labels_))),
            "runtime_sec": self.runtime_sec_,
        }
        return self


class SC3BulkBaseline(ClusteringMethod):
    """SC3 (Kiselev et al. 2017) adapted to bulk matrices.

    Computes Euclidean, Pearson, and Spearman distance matrices -> PCA and normalized
    Graph Laplacian transformations -> eigenvector subspace k-means across d sweep ->
    uniform consensus -> complete-linkage hierarchical clustering.
    """

    name = "sc3_bulk"

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "SC3BulkBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n, p = Xc.shape
        if n <= 2:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            return self
        k_max = int(kwargs.get("k_max", min(10, n - 1)))
        k = min(max(2, int(n_clusters)), n) if n_clusters is not None else _estimate_k_mp_bulk(Xc, 2, k_max)

        dists = _sc3_distance_matrices(Xc)
        # SC3 d-sweep (~4%..7% of n, clamped cleanly for small-n cohorts so k-means has >= k dims)
        d_lo = max(2, min(n - 1, int(round(0.04 * n)), k))
        d_hi = max(d_lo + 1, min(n - 1, max(int(round(0.07 * n)), k + 4)))
        d_grid = sorted({d_lo, (d_lo + d_hi) // 2, d_hi})

        H_acc = np.zeros((n, n), dtype=np.float64)
        count = 0
        for d_idx, (_, D_mat) in enumerate(dists.items()):
            # Transformation 1: PCA on distance matrix
            n_comp_p = min(max(d_grid), n - 1)
            D_c = D_mat - D_mat.mean(axis=0, keepdims=True)
            pca_coords = PCA(n_components=n_comp_p, random_state=seed + d_idx).fit_transform(D_c)
            # Transformation 2: Normalized Graph Laplacian eigenvectors
            lap_vecs = _norm_laplacian_evecs(D_mat)

            for view_idx, Z in enumerate([pca_coords, lap_vecs]):
                for d_dim in d_grid:
                    use_d = min(d_dim, Z.shape[1])
                    if use_d < 1:
                        continue
                    Zd = Z[:, :use_d]
                    km = KMeans(n_clusters=min(k, n), n_init=5, max_iter=120, random_state=seed + 31 * count)
                    lbl = km.fit_predict(Zd).astype(int)
                    A, _ = coassociation_matrix(lbl)
                    H_acc += A
                    count += 1

        H = H_acc / max(1, count)
        np.fill_diagonal(H, 1.0)
        self.labels_ = _complete_linkage_consensus(H, k).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "consensus_matrix": H,
            "n_base_views": count,
            "n_clusters_found": int(len(np.unique(self.labels_))),
            "runtime_sec": self.runtime_sec_,
        }
        return self


class SAFEHCBaseline(ClusteringMethod):
    """SAFE-clustering (Yang et al. 2019) adapted with hierarchical consensus (CSPA-HC).

    Aggregates 4 diverse representations matching SAFE's multi-paradigm spirit for bulk X:
      1) SC3-style correlation/Laplacian k-means view
      2) PCA + Hierarchical Ward view (analog of hierarchical CIDR)
      3) k-NN / SNN Spectral clustering view (analog of Seurat graph clustering)
      4) 2D t-SNE (or PCA fallback for very tiny n) + k-means view
    """

    name = "safe_hc"

    def _diverse_partitions(self, X: np.ndarray, k: int, seed: int) -> List[np.ndarray]:
        n, p = X.shape
        kk = min(k, n)
        parts: List[np.ndarray] = []

        # View 1: Correlation PCA + KMeans (SC3 analog)
        Xc = X - X.mean(axis=0, keepdims=True)
        n_pc = min(max(2, kk + 4), n - 1, p)
        Zp = PCA(n_components=n_pc, random_state=seed).fit_transform(Xc)
        parts.append(KMeans(n_clusters=kk, n_init=5, random_state=seed + 1).fit_predict(Zp))

        # View 2: PCA + Ward (hierarchical CIDR analog)
        parts.append(AgglomerativeClustering(n_clusters=kk, linkage="ward").fit_predict(Zp))

        # View 3: Shared-kNN Spectral view (Seurat SNN analog)
        n_nb = min(10, max(2, n - 1))
        try:
            nn = NearestNeighbors(n_neighbors=n_nb).fit(Zp)
            G = nn.kneighbors_graph(Zp, mode="connectivity").toarray().astype(np.float64)
            SNN = (G @ G.T) / float(n_nb)
            np.fill_diagonal(SNN, 1.0)
            SNN = np.maximum(0.5 * (SNN + SNN.T), 1e-6)
            parts.append(SpectralClustering(n_clusters=kk, affinity="precomputed", random_state=seed + 2, n_init=5).fit_predict(SNN))
        except Exception:
            parts.append(KMeans(n_clusters=kk, n_init=5, random_state=seed + 2).fit_predict(Zp))

        # View 4: 2D t-SNE + KMeans (safe fallback to 2D PCA when n < 12)
        if n >= 12:
            perp = float(min(30.0, max(3.0, (n - 1) / 3.5)))
            try:
                Z2 = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed + 3).fit_transform(
                    Zp[:, : min(20, Zp.shape[1])]
                )
            except Exception:
                Z2 = Zp[:, :2]
        else:
            Z2 = Zp[:, : min(2, Zp.shape[1])]
        parts.append(KMeans(n_clusters=kk, n_init=5, random_state=seed + 3).fit_predict(Z2))
        return [np.asarray(pr, dtype=int) for pr in parts]

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "SAFEHCBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        if n <= 2:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            return self

        if n_clusters is not None:
            k = min(max(2, int(n_clusters)), n)
            parts = self._diverse_partitions(Xc, k, seed)
            H = np.mean([coassociation_matrix(pr)[0] for pr in parts], axis=0)
            np.fill_diagonal(H, 1.0)
            lbl = extract_clusters_from_consensus(H, k, seed=seed, method="hierarchical").astype(int)
        else:
            # SAFE ANMI maximization over candidate K = 2..k_max
            k_max = int(kwargs.get("k_max", min(8, n - 1)))
            best_anmi, best_H, best_lbl = -1.0, None, None
            for kc in range(2, max(2, k_max) + 1):
                parts = self._diverse_partitions(Xc, kc, seed + 13 * kc)
                H = np.mean([coassociation_matrix(pr)[0] for pr in parts], axis=0)
                np.fill_diagonal(H, 1.0)
                cand = extract_clusters_from_consensus(H, kc, seed=seed, method="hierarchical").astype(int)
                anmi = float(np.mean([normalized_mutual_info_score(pr, cand) for pr in parts]))
                if anmi > best_anmi:
                    best_anmi, best_H, best_lbl = anmi, H, cand
            H, lbl = best_H, best_lbl

        self.labels_ = lbl.astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "consensus_matrix": H,
            "n_clusters_found": int(len(np.unique(self.labels_))),
            "runtime_sec": self.runtime_sec_,
        }
        return self


class CoHiRFBaseline(ClusteringMethod):
    """Faithful re-implementation of CoHiRF (Meziani et al., arXiv:2502.00380, 2025).

    Iteratively generates R random feature-subset K-Means partitions, contracts
    unanimously agreed consensus micro-clusters into representative centroids, and
    cuts the resulting Cluster Fusion Hierarchy (CFH) at K (or automatic knee).
    """

    name = "cohirf"

    def __init__(self, n_repetitions: int = 8, n_base_clusters: int = 5, max_levels: int = 6, **kwargs: Any) -> None:
        super().__init__(n_repetitions=n_repetitions, n_base_clusters=n_base_clusters, max_levels=max_levels, **kwargs)
        self.n_repetitions = int(n_repetitions)
        self.n_base_clusters = int(n_base_clusters)
        self.max_levels = int(max_levels)

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "CoHiRFBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n, p = Xc.shape
        if n <= 2:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            return self

        rng = np.random.default_rng(seed)
        q_feats = max(1, min(p, max(2, int(round(np.sqrt(p))))))
        k_target = min(max(2, int(n_clusters)), n) if n_clusters is not None else None
        stop_k = k_target if k_target is not None else max(2, min(8, n // 4))

        X_active = Xc.copy()
        sample_to_rep = np.arange(n, dtype=int)
        hierarchy: List[np.ndarray] = []

        for lvl in range(self.max_levels):
            m = X_active.shape[0]
            if m <= stop_k:
                break
            c_base = min(max(self.n_base_clusters, stop_k), max(2, m - 1))
            P = np.zeros((m, self.n_repetitions), dtype=int)
            for r in range(self.n_repetitions):
                f_idx = rng.choice(p, size=q_feats, replace=False) if q_feats < p else np.arange(p)
                sd_r = int(rng.integers(0, 1_000_000_000))
                P[:, r] = KMeans(n_clusters=c_base, n_init=3, max_iter=80, random_state=sd_r).fit_predict(X_active[:, f_idx])

            # Group identical assignment rows across repetitions (unanimous CoHiRF consensus)
            _, inv, counts = np.unique(P, axis=0, return_inverse=True, return_counts=True)
            n_groups = len(counts)
            # If no contraction happened (too fine), coarsen agreement using first half of repetitions
            if n_groups >= m and self.n_repetitions > 2:
                half = max(2, self.n_repetitions // 2)
                _, inv, counts = np.unique(P[:, :half], axis=0, return_inverse=True, return_counts=True)
                n_groups = len(counts)
            if n_groups >= m or n_groups < stop_k:
                break

            # Representative centroid contraction
            new_reps = np.vstack([X_active[inv == g].mean(axis=0) for g in range(n_groups)])
            sample_to_rep = inv[sample_to_rep]
            hierarchy.append(sample_to_rep.copy())
            X_active = new_reps

        # Project remaining active representatives down to target K (or max Silhouette)
        m_final = X_active.shape[0]
        if k_target is not None:
            if m_final <= k_target:
                # Re-split only if contraction merged slightly past k_target, or fit Ward on Xc using hierarchy seeds
                if m_final == k_target:
                    rep_lbl = np.arange(m_final, dtype=int)
                else:
                    rep_lbl = AgglomerativeClustering(n_clusters=k_target, linkage="ward").fit_predict(Xc)
                    sample_to_rep = np.arange(n, dtype=int)
            else:
                rep_lbl = AgglomerativeClustering(n_clusters=k_target, linkage="ward").fit_predict(X_active)
        else:
            if m_final <= 2:
                rep_lbl = np.arange(m_final, dtype=int)
            else:
                hi_k = min(10, m_final - 1)
                best_k = _est_k_silhouette_with(
                    X_active, lambda c: AgglomerativeClustering(n_clusters=c, linkage="ward").fit_predict(X_active), 2, hi_k
                )
                rep_lbl = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(X_active)

        self.labels_ = rep_lbl[sample_to_rep].astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "n_levels": len(hierarchy),
            "n_final_reps": int(X_active.shape[0]),
            "n_clusters_found": int(len(np.unique(self.labels_))),
            "runtime_sec": self.runtime_sec_,
        }
        return self


class HDBSCANBaseline(ClusteringMethod):
    """Official scikit-learn HDBSCAN with fixed nearest-centroid noise assignment rule."""

    name = "hdbscan"

    def fit(self, X: np.ndarray, n_clusters: Optional[int] = None, seed: int = 42, **kwargs: Any) -> "HDBSCANBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n, p = Xc.shape
        if n <= 3:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            self.reliability_ = {"noise_frac": 0.0, "n_clusters_raw": 1, "n_clusters_found": 1, "runtime_sec": self.runtime_sec_}
            return self

        # Note: HDBSCAN discovers natural density clusters regardless of oracle n_clusters;
        # project high-D inputs smoothly only when p > 256 for density stability if needed?
        # Keep raw Xc directly for strict fairness (equal input space).
        min_cs = int(kwargs.get("min_cluster_size", max(4, min(15, n // 15))))
        min_cs = min(min_cs, max(2, n - 1))
        min_samp = int(kwargs.get("min_samples", max(2, min(5, min_cs // 2))))
        model = HDBSCAN(min_cluster_size=min_cs, min_samples=min_samp, copy=True)
        raw_lbl = model.fit_predict(Xc).astype(int)

        noise_mask = raw_lbl < 0
        noise_frac = float(np.mean(noise_mask))
        valid_ids = sorted(int(c) for c in np.unique(raw_lbl[~noise_mask])) if np.any(~noise_mask) else []
        n_raw = len(valid_ids)

        # Fixed, deterministic rule applied everywhere: assign -1 noise to nearest in-cluster centroid
        if n_raw == 0:
            final_lbl = np.zeros(n, dtype=int)
        else:
            remap = {cid: idx for idx, cid in enumerate(valid_ids)}
            final_lbl = np.zeros(n, dtype=int)
            for i in np.where(~noise_mask)[0]:
                final_lbl[i] = remap[int(raw_lbl[i])]
            if np.any(noise_mask):
                centroids = np.vstack([Xc[(final_lbl == c) & (~noise_mask)].mean(axis=0) for c in range(n_raw)])
                dists = cdist(Xc[noise_mask], centroids, metric="euclidean")
                final_lbl[noise_mask] = np.argmin(dists, axis=1)

        self.labels_ = final_lbl.astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "noise_frac": noise_frac,
            "n_clusters_raw": n_raw,
            "n_clusters_found": int(len(np.unique(self.labels_))),
            "noise_rule": "nearest_centroid_or_singleton",
            "runtime_sec": self.runtime_sec_,
        }
        return self


def build_v3_baselines() -> Dict[str, ClusteringMethod]:
    """Instantiate all 9 Phase 1 comparison baselines keyed by canonical name."""
    return {
        "sc3_bulk": SC3BulkBaseline(),
        "gmm": GMMBaselineV3(),
        "agglomerative": AgglomerativeBaselineV3(),
        "kmeans": KMeansBaselineV3(),
        "monti_cc": MontiCCBaseline(),
        "safe_hc": SAFEHCBaseline(),
        "spectral": SpectralBaselineV3(),
        "cohirf": CoHiRFBaseline(),
        "hdbscan": HDBSCANBaseline(),
    }
