# Method Cards: Implemented Algorithms & Baselines

This document summarizes every clustering algorithm implemented under the unified `ClusteringMethod` interface (`fit`, `predict_labels`, `get_reliability`).

---

## 1. Classical Baselines (`src/baselines/classical.py`)
- **`KMeans`**: Lloyd/Elkan $k$-means (`n_init=10`). Fast, spherical Euclidean bias; vulnerable to noisy dimensions and outliers.
- **`Hierarchical_Ward`**: Agglomerative clustering with Ward linkage. Deterministic given $X$; sensitive to high-dimensional noise and non-spherical clusters.
- **`Spectral`**: Nearest-neighbor affinity graph spectral clustering (RBF fallback). Captures non-convex manifolds but degrades when k-NN graph disconnects under high $p/n$ or noise.
- **`GMM`**: Diagonal-covariance Gaussian Mixture Model with `reg_covar=1e-4` for $p \gg n$ numerical stability. Produces posterior max-probability scores.
- **`StdConsensus_EAC`** *(Monti et al. 2003; Fred & Jain 2005)*: Subsampled $k$-means ensemble (20 runs, 85% subsample) aggregated into a uniform co-association matrix clustered via average linkage.
- **`Ensemble_CSPA`** *(Strehl & Ghosh 2002)*: Cluster-based Similarity Partitioning Algorithm using spectral clustering on the average co-association matrix.
- **`Ensemble_MCLA`** *(Strehl & Ghosh 2002)*: Meta-CLustering Algorithm clustering hyperedges via Jaccard similarity and assigning samples by soft meta-cluster membership.

---

## 2. Phase 2 Literature Methods (`src/baselines/literature.py`)
- **`Lit_LWEC_2018`** *(Huang, Wang & Lai 2018)*: Locally Weighted Evidence Accumulation; weights base clusters by $\exp(-H(C_k|\Pi)/\theta)$.
- **`Lit_SDGCA_2024`** *(Zhang et al. 2024, `arXiv:2411.00904`)*: Combines cluster-size/entropy-weighted similarity $S$ with 2-step random-walk high-order dissimilarity $D$.
- **`Lit_GPEC_2025`** *(Zhang et al. 2025, `arXiv:2506.02053`)*: Min-max simplex weighting balancing ensemble consensus proximity and partition diversity.
- **`Lit_SCMax_2025`** *(Zhang et al. Nov 2025 / AAAI 2026, `arXiv:2511.09211`)*: Self-supervised nearest-neighbor consensus maximization over structure-smoothed representations.
- **`Lit_DIVI_2026`** *(Chen Apr 2026, `arXiv:2604.06864`)*: Iterative feature-gated diagonal GMM updating global feature gates from between/within-cluster variance ratios.
- **`Lit_GMM3WD_2026`** *(Ma & Li Apr 2026, Sci. Rep.)*: Validity-weighted co-association (Silhouette + CH + DB) + spectral-embedded GMM + Otsu thresholding into Core/Boundary/Trivial sets.
- **`Lit_SPEC_2026`** *(Liu, Yu & Blair Aug 2026, J. Appl. Stat.)*: Item-level subsampled stability weighting on co-associations + spectral partitioning.

---

## 3. NACC Ablation Variants (`src/nacc/pipeline.py`) & Feature Comparators
- **`NACC_V1`**: Single-run $k$-means baseline.
- **`NACC_V2`**: Noise-aware multi-view base ensemble (DIVI-style gating + random projections + additive jitter + subsampling) + uniform consensus.
- **`NACC_V3_hybrid`**: `V2` + Hybrid GA-PSO feature optimization $W$ under repeated perturbations, uniform consensus.
- **`NACC_V4_hybrid`**: `V3` + Core/Halo/Uncertain sample stability $R_m$ propagated into consensus (`use_error_weights=False`).
- **`NACC_V5_hybrid`**: `V3` + partition error weights $w_m$ + dissimilarity matrix $D_H$ (`use_sample_stability=False`).
- **`NACC_V6_hybrid`**: Full NACC uniting noise-aware base views, Hybrid GA-PSO feature weights $W$, Core/Halo/Uncertain sample reliability $R_m$, partition error weights $w_m$, dissimilarity $D_H$, and 5-axis cluster reliability fingerprints.
- **`NACC_V6_ga` / `NACC_V6_pso` / `NACC_V6_filter`**: Feature-optimization comparators replacing Hybrid GA-PSO with GA-only, PSO-only, or non-metaheuristic DIVI-contrast filtering.
