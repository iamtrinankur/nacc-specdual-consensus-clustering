# Module Documentation (`src/`)

## Core Interfaces & Utilities
- [`src/base.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/base.py): Defines `ClusteringMethod` (`fit(X, n_clusters, seed)`, `predict_labels()`, `get_reliability()`).
- [`src/utils.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/utils.py): Input sanitization (`NaN`/`Inf` median imputation), masked co-association matrices, Hungarian cluster label alignment (`align_labels`), spectral/hierarchical consensus extraction, internal validity (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`, `Dunn`), external validity (`ARI`, `NMI`, `AMI`, `Purity`), and cluster centroid distance embeddings.

## NACC Framework (`src/nacc/`)
- [`perturbations.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/nacc/perturbations.py): Six controlled perturbation engines (`additive_noise`, `feature_dropout`, `sample_resampling`, `outliers`, `distribution_shift`, `batch_effect`).
- [`base_clustering.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/nacc/base_clustering.py): Noise-aware multi-view partition generator cycling across DIVI-style feature gating, Gaussian random projections, additive noise + subsampling, and hybrid views using K-means, Ward, and diagonal GMM.
- [`feature_opt.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/nacc/feature_opt.py): GA-only, PSO-only, Hybrid GA-PSO, and non-metaheuristic filter optimizers maximizing $F(W) = \lambda_1\text{Stability} + \lambda_2\text{Separation} - \lambda_3\text{NoiseSensitivity} - \lambda_4\text{FeatureComplexity}$ across repeated perturbations.
- [`stability.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/nacc/stability.py): Aligned per-sample stability $s_i$, normalized entropy $h_i$, Core/Halo/Uncertain taxonomy, and sample reliability matrices $R_m$.
- [`consensus.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/nacc/consensus.py): Partition error weights $w_m$, weighted co-association $H^+$, weighted dissimilarity $D_H$, and net consensus $\tilde{H}$.
- [`reliability.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/nacc/reliability.py): 5-axis cluster reliability fingerprint computation across perturbation severities.
- [`validation.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/nacc/validation.py): Three-tier validation including stratified CV KNN, Random Forest, and RBF SVM downstream probes.
- [`pipeline.py`](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/nacc/pipeline.py): Unified `NACC` estimator supporting ablations `V1`–`V6`.
