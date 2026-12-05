# Phase 1 Report: Comparison Baselines (`reports_v3/phase1_baselines.md`)

**Date:** 2026-12-04  
**Module:** [src/newalgo/baselines_v3.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/newalgo/baselines_v3.py)  
**Baseline Cards:** [docs_v3/baseline_cards.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/docs_v3/baseline_cards.md)  
**Unit Tests:** [tests/test_baselines_v3.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/tests/test_baselines_v3.py) (`3 passed in 9.00s`)

---

## 1. Literature & Package Verification of All 9 Baselines

Before writing any code, each baseline was verified against installed Python libraries (`scikit-learn 1.9.0`, `scipy 1.17.1`) and OpenAlex / arXiv metadata (`2026-12-04`):

| Baseline ID | Canonical Paper Verified | Environment Availability | Chosen Implementation & Adaptation |
| :--- | :--- | :--- | :--- |
| **`kmeans`** | MacQueen (1967) / Lloyd (1982) | Official `sklearn.cluster.KMeans` | `n_init=10`; `n_clusters=None` selects `K` via Silhouette maximization (`2..k_max`). |
| **`gmm`** | McLachlan & Peel (2000) | Official `sklearn.mixture.GaussianMixture` | Diagonal covariance (`reg_covar=1e-4`, `n_init=3`) for `p >> n` stability; `n_clusters=None` via minimum BIC. |
| **`agglomerative`** | Ward (1963) | Official `sklearn.cluster.AgglomerativeClustering` | Ward linkage; `n_clusters=None` via Silhouette maximization. |
| **`spectral`** | Ng, Jordan & Weiss (2002) | Official `sklearn.cluster.SpectralClustering` | `nearest_neighbors` affinity (`n_nb=min(10, n-1)`) with `rbf_kernel` fallback; `n_clusters=None` via normalized Laplacian eigengap. |
| **`monti_cc`** | Monti et al. (2003, `10.1023/a:1023949509487`) | Faithful Python implementation | Subsampled (`0.80`) KMeans ensemble (`n_partitions=20`) -> average-linkage hierarchical clustering on `1 - H`; `n_clusters=None` via Monti CDF relative area delta. |
| **`sc3_bulk`** | Kiselev et al. (2017, *Nature Methods*, `10.1038/nmeth.4236`) | Faithful bulk adaptation (R Bioconductor `SC3` absent) | Computes Euclidean, `1 - Pearson`, and `1 - Spearman` distance matrices, applies PCA + normalized Graph Laplacian eigenvector sweeps (`18` KMeans views), and extracts clusters via complete-linkage on `1 - H`; `n_clusters=None` via Marchenko-Pastur eigenvalue bulk-edge count. |
| **`safe_hc`** | Yang et al. (2019, *Bioinformatics*, `10.1093/bioinformatics/bty793`) | Faithful bulk adaptation (`SAFEclustering` R absent) | Replaces scRNA-specific UMI steps with 4 diverse bulk representations (Correlation-PCA+KMeans, PCA+Ward, SNN-graph Spectral, 2D t-SNE+KMeans) aggregated via CSPA hierarchical consensus; `n_clusters=None` via maximum ANMI. |
| **`cohirf`** | Meziani, Belucci, Lounici & Kostic (`arXiv:2502.00380`, Feb 2025) | Faithful Python implementation (`cohirf` PyPI absent) | Iterative random feature-subset KMeans (`q = round(sqrt(p))`, `R = 8`), unanimous/majority micro-cluster consensus contraction to representative centroids, and Ward cut on the Cluster Fusion Hierarchy. |
| **`hdbscan`** | Campello, Moulavi & Sander (2013) | Official `sklearn.cluster.HDBSCAN` (`sklearn 1.9.0`) | Fixed noise-handling rule (applied everywhere): raw `noise_frac` and `n_clusters_raw` are logged in `get_reliability()`, and any `-1` noise samples are assigned to the nearest discovered cluster centroid (or cluster `0` if 100% noise). |

---

## 2. Unit Tests & Documented Behavioral Sanity Checks

All tests in [tests/test_baselines_v3.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/tests/test_baselines_v3.py) pass (`3 passed in 9.00s` with `OMP_NUM_THREADS=1`):
- **Clean Isotropic Blobs (`n=120, p=30, K=3`):** All `8` `K`-parameterized baselines exceed `ARI >= 0.85`; `hdbscan` exceeds `0.50` while preserving density separation.
- **Estimated `K` & Seed Determinism:** All 9 methods run cleanly under `n_clusters=None` and produce bit-identical labels across repeated calls with identical `seed`.
- **Published/Documented Behaviors:** `spectral` beats `kmeans` by `> 0.50` ARI on concentric circles; `sc3_bulk` builds `>= 12` multi-metric/transform views; `cohirf` executes representative hierarchy contraction; `hdbscan` detects injected outliers (`noise_frac > 0`) while returning clean non-negative labels; and all 9 baselines handle `p >> n` (`36 × 200`), constant columns, and missing NaNs safely.
