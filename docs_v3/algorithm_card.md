# Algorithm Card: `SpecDual-EC` (`docs_v3/algorithm_card.md`)

**Module:** `src/newalgo/specdual_ec.py`  
**Classes & Variants:** `SpecDualEC` (`specdual_ec`), `specdual_uniform` (`variant="uniform"`), ablations `specdual_noscreen`, `specdual_euconly`  
**API:** `ClusteringMethod` (`fit(X, n_clusters=None|int, seed=42)`, `predict_labels()`, `get_reliability()`)

---

## 1. Algorithmic Overview

`SpecDual-EC` (Feature-Screened Multi-Metric Spectral & Error-Weighted Dissimilarity Consensus) is an unsupervised clustering algorithm engineered for high-dimensional, heavy-tailed, scale-heterogeneous, and multi-class biomedical matrices (`n = 50..1,500`, `p = 7..61,360`).

1. **Continuous Outlier Winsorization (`[q0.5%, q99.5%]`):** Clips extreme continuous per-feature sample spikes (`n >= 25`, skipping low-cardinality discrete features `<= 5` unique values).
2. **Wrapper-Free Dual Contrast Feature Screening (`w in [0.10, 1.0]^p`):** Combines stabilized MAD-contrast (`(q90 - q10) / max(MAD, 0.15*std)`) and relative log-dispersion into smooth relevance weights (`screen_gamma = 0.8`), subsampling top `1500` active features for fast Spearman calculation when `p > 1500`.
3. **Dual-Scale Multi-Metric Spectral Portfolio (`M = 12` deterministic bases):**
   - *Global RBF Normalized Laplacians (`L_sym`)* across Winsorized-Euclidean (`glap_rob`), Pearson/Cosine (`glap_cos`), and Spearman Rank (`glap_spear`), clustered across mid/high eigenvector bands (`d_mid = max(k+3, 0.05*n)`, `d_hi = min(16, max(d_mid+2, 0.08*n))`).
   - *Self-Tuning Mutual-kNN Laplacians* (`Zelnik-Manor` local sigma at `k_loc = 0.06*n`) on Euclidean (`knn_rob`) and Cosine (`knn_cos`) distances at exact `d = k` (Ng-Jordan-Weiss row-normalized) and `k+2`.
   - *Screened Similarity-PCA + Ward* (`pca_rob`, `pca_cos`) for convex cluster refinement.
4. **Consensus Aggregation & Cached `est-K` Selection:**
   - Default `specdual_ec`: intrinsic-embedding-evaluated floored reliability weights (`0.70*softmax(-1.5*frob_err + 1.5*sil) + 0.30/M`) + `0.30 * D_H` subtraction + average-linkage hierarchical clustering.
   - Simpler parity variant `specdual_uniform`: uniform `1/M` co-association + average linkage (`0.5676` Oracle / `0.5812` Est-`K` held-out ARI, matching `specdual_ec` with fewer hyperparameters).
   - When `n_clusters=None`, spectral bases are computed **once**, swept over `K in 2..min(10, n-1)`, and scored via `0.65 * sil_geom + 0.35 * (sil_cons * (1 - 0.5*pac))`.

---

## 2. Complexity, Hyperparameters & Empirical Scope

| Property | Specification (Frozen `C4`) |
| :--- | :--- |
| **Frozen Defaults** | `screen_gamma=0.8`, `alpha_dissim=0.30`, `beta_weight=1.5`, `knn_k_frac=0.06`, `top_spear_cap=1500`, `consensus_linkage="average"` |
| **Time Complexity** | `O(n^2 * min(p, 1500) + n^2 * p + 5 * n^3)` (~`3.40s` mean held-out Oracle; `7.41s` Est-`K`) |
| **Peak Memory** | Mean `106.1 MB` (`max 300.0 MB` across `n <= 1,080, p <= 61,359`) |
| **Strong Regimes** | High-D omics (`0.666` ARI), GEMLeR arrays (`0.761`), multi-class `K >= 3` (`0.654`), protein/low-D `mice_protein` (`0.782` vs baselines `<= 0.30`), unknown `K` (`0.570`), outliers/norm-scaling/t-noise stress |
| **Failure / Limit Regimes** | Weak outcome-proxy labels (`chemo_taxane -0.011`), dense binary/QSAR tabular features (`qsar_biodeg -0.039`), heavy random feature dropout (`>= 30%`, where `safe_hc` leads), unadjusted multi-batch confounding (`batch_shift`), `n > 3,000` (quadratic scaling) |

---

## 3. Minimal Usage Example

```python
from src.newalgo.specdual_ec import SpecDualEC

model = SpecDualEC()  # Frozen Config C4 defaults
labels_estk = model.fit(X_standardized, n_clusters=None, seed=42).predict_labels()
reliability = model.get_reliability()  # consensus_matrix, pac, sil_consensus, feature_weights
```
