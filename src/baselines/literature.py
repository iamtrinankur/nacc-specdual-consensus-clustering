"""Faithful implementations/adaptations of verified Phase 2 literature methods."""

from __future__ import annotations

import time
from typing import Any, List, Tuple
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from src.base import ClusteringMethod
from src.nacc.base_clustering import compute_divi_feature_gates
from src.utils import coassociation_matrix, extract_clusters_from_consensus, sanitize_input


def _diverse_base_ensemble(
    X: np.ndarray,
    n_clusters: int,
    n_partitions: int = 20,
    seed: int = 42,
) -> List[np.ndarray]:
    """Generate diverse base partitions across multiple algorithms and k values."""
    n = X.shape[0]
    k_base = min(max(2, n_clusters), n)
    rng = np.random.default_rng(seed)
    parts: List[np.ndarray] = []
    for m in range(n_partitions):
        s = int(rng.integers(0, 1_000_000_000))
        k_m = k_base if m % 3 == 0 else min(n - 1, max(2, k_base + int(rng.choice([-1, 0, 1, 2]))))
        if m % 4 == 3 and n > 10:
            lbl = AgglomerativeClustering(n_clusters=k_m, linkage="ward").fit_predict(X)
        else:
            lbl = KMeans(n_clusters=k_m, n_init=3, max_iter=100, random_state=s).fit_predict(X)
        parts.append(lbl.astype(int))
    return parts


class LWECBaseline(ClusteringMethod):
    """Huang, Wang & Lai (2018) Locally Weighted Evidence Accumulation (LWEC)."""

    name = "Lit_LWEC_2018"

    def __init__(self, n_partitions: int = 20, theta: float = 0.5, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, theta=theta, **kwargs)
        self.n_partitions = n_partitions
        self.theta = theta

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "LWECBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        parts = _diverse_base_ensemble(Xc, n_clusters, self.n_partitions, seed)
        M = len(parts)

        # Compute cluster-level entropy uncertainty H(C) across other partitions
        LWCA = np.zeros((n, n), dtype=np.float64)
        for m_idx, lbl_m in enumerate(parts):
            clusters_m = np.unique(lbl_m)
            for c in clusters_m:
                c_mask = lbl_m == c
                n_c = int(np.sum(c_mask))
                if n_c == 0:
                    continue
                ent_sum = 0.0
                for j_idx, lbl_j in enumerate(parts):
                    if j_idx == m_idx:
                        continue
                    sub_j = lbl_j[c_mask]
                    _, cnts = np.unique(sub_j, return_counts=True)
                    probs = cnts / float(n_c)
                    ent_sum += -float(np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
                eci = float(np.exp(-ent_sum / (self.theta * max(1, M))))
                LWCA[np.ix_(c_mask, c_mask)] += eci

        LWCA /= float(M)
        np.fill_diagonal(LWCA, 1.0)
        self.labels_ = extract_clusters_from_consensus(LWCA, n_clusters=n_clusters, seed=seed, method="agglomerative")
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"H_pos": LWCA, "runtime_sec": self.runtime_sec_}
        return self


class SDGCABaseline(ClusteringMethod):
    """Zhang et al. (2024, arXiv:2411.00904) Similarity & Dissimilarity Guided Co-Association (SDGCA)."""

    name = "Lit_SDGCA_2024"

    def __init__(self, n_partitions: int = 20, gamma: float = 0.35, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, gamma=gamma, **kwargs)
        self.n_partitions = n_partitions
        self.gamma = gamma

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "SDGCABaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        parts = _diverse_base_ensemble(Xc, n_clusters, self.n_partitions, seed)
        M = len(parts)

        # Size- and entropy-weighted similarity matrix S
        S = np.zeros((n, n), dtype=np.float64)
        for m_idx, lbl_m in enumerate(parts):
            for c in np.unique(lbl_m):
                c_mask = lbl_m == c
                n_c = int(np.sum(c_mask))
                if n_c <= 1:
                    continue
                ent_sum = 0.0
                for j_idx, lbl_j in enumerate(parts):
                    if j_idx == m_idx:
                        continue
                    _, cnts = np.unique(lbl_j[c_mask], return_counts=True)
                    probs = cnts / float(n_c)
                    ent_sum += -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
                norm_ent = ent_sum / max(1e-8, float(M - 1) * np.log(max(2, n_c)))
                size_pen = 1.0 / np.log1p(n_c)
                w_c = float(np.exp(-norm_ent)) * (0.5 + 0.5 * size_pen)
                S[np.ix_(c_mask, c_mask)] += w_c

        S /= max(float(S.max()), 1e-8)
        np.fill_diagonal(S, 1.0)

        # High-order random-walk transition proximity P -> P^2 to derive dissimilarity D
        row_sum = np.maximum(S.sum(axis=1, keepdims=True), 1e-8)
        P = S / row_sum
        P2 = P @ P
        P2_sym = 0.5 * (P2 + P2.T)
        P2_norm = P2_sym / max(float(P2_sym.max()), 1e-8)
        D = np.clip(1.0 - P2_norm, 0.0, 1.0)
        np.fill_diagonal(D, 0.0)

        CA_promoted = np.clip(S - self.gamma * D, 0.0, 1.0)
        np.fill_diagonal(CA_promoted, 1.0)
        self.labels_ = extract_clusters_from_consensus(CA_promoted, n_clusters=n_clusters, seed=seed)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"H_pos": S, "D_H": D, "H_net": CA_promoted, "runtime_sec": self.runtime_sec_}
        return self


class GPECBaseline(ClusteringMethod):
    """Zhang et al. (2025, arXiv:2506.02053) Bias-Diversity Min-Max Weighted Consensus (GPEC)."""

    name = "Lit_GPEC_2025"

    def __init__(self, n_partitions: int = 20, lam: float = 0.5, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, lam=lam, **kwargs)
        self.n_partitions = n_partitions
        self.lam = lam

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "GPECBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        parts = _diverse_base_ensemble(Xc, n_clusters, self.n_partitions, seed)
        A_list = [coassociation_matrix(p)[0] for p in parts]
        M = len(A_list)
        w = np.full(M, 1.0 / M, dtype=np.float64)

        # Alternating projection on simplex balancing consensus alignment and diversity
        A_stack = np.stack(A_list, axis=0)  # (M, n, n)
        for _ in range(10):
            H = np.tensordot(w, A_stack, axes=(0, 0))
            dists = np.array([float(np.mean((A_list[m] - H) ** 2)) for m in range(M)])
            # Penalize very noisy outliers while keeping diversity
            med_d = float(np.median(dists)) + 1e-8
            scores = -np.abs(dists - 0.8 * med_d) / med_d
            scores -= np.max(scores)
            w_new = np.exp(self.lam * scores)
            w = w_new / np.sum(w_new)

        H_final = np.tensordot(w, A_stack, axes=(0, 0))
        np.fill_diagonal(H_final, 1.0)
        self.labels_ = extract_clusters_from_consensus(H_final, n_clusters=n_clusters, seed=seed)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"H_pos": H_final, "partition_weights": w, "runtime_sec": self.runtime_sec_}
        return self


class SCMaxBaseline(ClusteringMethod):
    """Zhang et al. (Late 2025 / AAAI 2026, arXiv:2511.09211) Self-Supervised Consensus Maximization (SCMax)."""

    name = "Lit_SCMax_2025"

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "SCMaxBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        k_target = min(max(2, n_clusters), n)

        # Build original k-NN graph
        from sklearn.neighbors import NearestNeighbors
        nn_k = min(10, max(2, n - 1))
        nbrs_orig = NearestNeighbors(n_neighbors=nn_k + 1).fit(Xc).kneighbors(return_distance=False)[:, 1:]

        # Evaluate consensus score across hierarchical cut levels using cluster-smoothed representation
        best_score = -1.0
        best_k_auto = k_target
        agg_full = AgglomerativeClustering(n_clusters=k_target, linkage="ward")
        target_labels = agg_full.fit_predict(Xc).astype(int)

        k_candidates = sorted(set([k_target] + list(range(2, min(8, n)))))
        for kc in k_candidates:
            lbl_c = target_labels if kc == k_target else AgglomerativeClustering(n_clusters=kc, linkage="ward").fit_predict(Xc)
            # Structure-aware self-supervised smoothing: blend sample with its cluster centroid
            centroids = np.vstack([Xc[lbl_c == c].mean(axis=0) for c in np.unique(lbl_c)])
            X_ss = 0.5 * Xc + 0.5 * centroids[lbl_c]
            nbrs_ss = NearestNeighbors(n_neighbors=nn_k + 1).fit(X_ss).kneighbors(return_distance=False)[:, 1:]
            # Nearest-neighbor consensus score
            agree = [len(set(nbrs_orig[i]) & set(nbrs_ss[i])) / float(nn_k) for i in range(n)]
            sc_val = float(np.mean(agree))
            if sc_val > best_score:
                best_score = sc_val
                best_k_auto = kc

        self.labels_ = target_labels
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {"nn_consensus_score": best_score, "auto_k": best_k_auto, "runtime_sec": self.runtime_sec_}
        return self


class DIVIGatingBaseline(ClusteringMethod):
    """Chen (Early 2026, arXiv:2604.06864) DIVI-style differentiable feature-gated variational clustering."""

    name = "Lit_DIVI_2026"

    def __init__(self, n_iters: int = 12, reg_sparse: float = 0.05, **kwargs: Any) -> None:
        super().__init__(n_iters=n_iters, reg_sparse=reg_sparse, **kwargs)
        self.n_iters = n_iters
        self.reg_sparse = reg_sparse

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "DIVIGatingBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n, p = Xc.shape
        k = min(max(2, n_clusters), n)

        gates = compute_divi_feature_gates(Xc)
        probs = None
        for _ in range(self.n_iters):
            Xg = Xc * gates[None, :]
            gmm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-4, n_init=2, random_state=seed)
            lbl = gmm.fit_predict(Xg)
            probs = gmm.predict_proba(Xg)
            # Update global feature gates via between-cluster vs within-cluster variance ratio
            grand_mean = Xc.mean(axis=0)
            between = np.zeros(p, dtype=np.float64)
            within = np.zeros(p, dtype=np.float64)
            for c in range(k):
                r_c = probs[:, c : c + 1]
                mass = float(r_c.sum()) + 1e-8
                mu_c = np.sum(r_c * Xc, axis=0) / mass
                between += mass * ((mu_c - grand_mean) ** 2)
                within += np.sum(r_c * ((Xc - mu_c[None, :]) ** 2), axis=0)
            ratio = between / (within + 1e-6)
            z = (ratio - np.median(ratio)) / (np.std(ratio) + 1e-6) - self.reg_sparse
            new_gates = 1.0 / (1.0 + np.exp(-np.clip(z, -6.0, 6.0)))
            gates = 0.5 * gates + 0.5 * np.clip(new_gates, 0.05, 1.0)

        self.labels_ = np.argmax(probs, axis=1).astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "feature_weights": gates,
            "stability_scores": probs.max(axis=1),
            "runtime_sec": self.runtime_sec_,
        }
        return self


class GMM3WDCEBaseline(ClusteringMethod):
    """Ma & Li (Early 2026, Sci. Rep.) GMM + Three-Way Decision Clustering Ensemble (GMM-3WD-CE)."""

    name = "Lit_GMM3WD_2026"

    def __init__(self, n_partitions: int = 20, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, **kwargs)
        self.n_partitions = n_partitions

    @staticmethod
    def _otsu_threshold(vals: np.ndarray) -> float:
        hist, bin_edges = np.histogram(vals, bins=20, range=(0.0, 1.0))
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        total = hist.sum()
        if total == 0:
            return 0.7
        best_var, best_t = -1.0, 0.7
        w0 = 0.0
        sum0 = 0.0
        sum_all = float(np.sum(hist * centers))
        for b in range(len(hist) - 1):
            w0 += hist[b]
            if w0 == 0:
                continue
            w1 = total - w0
            if w1 == 0:
                break
            sum0 += hist[b] * centers[b]
            m0 = sum0 / w0
            m1 = (sum_all - sum0) / w1
            var_b = w0 * w1 * ((m0 - m1) ** 2)
            if var_b > best_var:
                best_var = var_b
                best_t = float(centers[b])
        return best_t

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "GMM3WDCEBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        k = min(max(2, n_clusters), n)
        parts = _diverse_base_ensemble(Xc, k, self.n_partitions, seed)

        # Weight base partitions by combined Silhouette, Calinski-Harabasz, Davies-Bouldin
        weights = np.zeros(len(parts), dtype=np.float64)
        for idx, lbl in enumerate(parts):
            if len(np.unique(lbl)) >= 2:
                sil = 0.5 * (float(silhouette_score(Xc, lbl)) + 1.0)
                ch = float(np.log1p(max(0.0, calinski_harabasz_score(Xc, lbl))))
                db = 1.0 / (1.0 + max(0.0, float(davies_bouldin_score(Xc, lbl))))
                weights[idx] = max(1e-3, sil + 0.1 * ch + db)
            else:
                weights[idx] = 1e-3
        weights /= np.sum(weights)

        H = np.zeros((n, n), dtype=np.float64)
        for w, lbl in zip(weights, parts):
            A, _ = coassociation_matrix(lbl)
            H += w * A
        np.fill_diagonal(H, 1.0)

        # Spectral embedding of weighted co-association followed by GMM
        vals, vecs = np.linalg.eigh(H)
        emb = vecs[:, -min(k, n) :]
        gmm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-4, n_init=3, random_state=seed)
        gmm_lbl = gmm.fit_predict(emb)
        probs = gmm.predict_proba(emb)
        max_p = probs.max(axis=1)

        # Three-way thresholds via Otsu
        t_high = max(0.65, self._otsu_threshold(max_p))
        t_low = min(0.45, 0.7 * t_high)
        groups = np.where(max_p >= t_high, "Core", np.where(max_p >= t_low, "Halo", "Uncertain"))

        # Differentiated assignment for boundary/trivial points by highest average H similarity to Core sets
        final_lbl = gmm_lbl.copy()
        core_mask = groups == "Core"
        if np.any(core_mask):
            for i in np.where(~core_mask)[0]:
                best_c, best_sim = int(final_lbl[i]), -1.0
                for c in range(k):
                    c_core = np.where(core_mask & (final_lbl == c))[0]
                    if len(c_core) > 0:
                        sim = float(np.mean(H[i, c_core]))
                        if sim > best_sim:
                            best_sim = sim
                            best_c = c
                final_lbl[i] = best_c

        self.labels_ = final_lbl.astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "H_pos": H,
            "partition_weights": weights,
            "stability_scores": max_p,
            "groups": groups,
            "runtime_sec": self.runtime_sec_,
        }
        return self


class SPECBaseline(ClusteringMethod):
    """Liu, Yu & Blair (Late 2026, J. Appl. Stat.) Stability-based Partitions for Ensemble Clustering (SPEC)."""

    name = "Lit_SPEC_2026"

    def __init__(self, n_partitions: int = 20, **kwargs: Any) -> None:
        super().__init__(n_partitions=n_partitions, **kwargs)
        self.n_partitions = n_partitions

    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "SPECBaseline":
        t0 = time.perf_counter()
        Xc = sanitize_input(X)
        n = Xc.shape[0]
        k = min(max(2, n_clusters), n)
        rng = np.random.default_rng(seed)

        # Generate partitions via subsampling and estimate item-level stability within each partition
        H = np.zeros((n, n), dtype=np.float64)
        denom = np.zeros((n, n), dtype=np.float64)

        all_parts = []
        for m in range(self.n_partitions):
            s = int(rng.integers(0, 1_000_000_000))
            sub_rng = np.random.default_rng(s)
            n_sub = max(k + 2, int(round(0.8 * n)))
            idx = np.sort(sub_rng.choice(n, size=min(n, n_sub), replace=False))
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            lbl_sub = KMeans(n_clusters=k, n_init=3, max_iter=100, random_state=s).fit_predict(Xc[idx])
            lbl_full = np.full(n, -1, dtype=int)
            lbl_full[idx] = lbl_sub
            all_parts.append((lbl_full, mask))

        # First-pass global co-association for item-level stability estimation
        num0 = np.zeros((n, n), dtype=np.float64)
        den0 = np.zeros((n, n), dtype=np.float64)
        for lbl, mask in all_parts:
            A, M = coassociation_matrix(lbl, mask)
            num0 += A * M
            den0 += M
        A0 = np.divide(num0, den0 + 1e-8)

        # Weight each sample's edge contribution in partition m by its normalized co-association consistency
        item_stab = np.zeros(n, dtype=np.float64)
        for lbl, mask in all_parts:
            A, M = coassociation_matrix(lbl, mask)
            obs = np.maximum(M.sum(axis=1), 1.0)
            agree = 1.0 - np.sum(np.abs(A - A0) * M, axis=1) / obs
            w_item = np.clip(agree, 0.05, 1.0)
            item_stab += w_item * mask
            W_m = np.outer(w_item, w_item)
            H += W_m * A * M
            denom += W_m * M

        H = np.divide(H, denom + 1e-8)
        np.fill_diagonal(H, 1.0)
        self.labels_ = extract_clusters_from_consensus(H, n_clusters=k, seed=seed, method="spectral")
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "H_pos": H,
            "stability_scores": item_stab / max(1, self.n_partitions),
            "runtime_sec": self.runtime_sec_,
        }
        return self
