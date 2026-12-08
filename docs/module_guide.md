# Module Documentation (`src/` & `experiments/`)

## Core Interfaces & Utilities
- [`src/base.py`](../src/base.py): Unified `ClusteringMethod` interface (`fit(X, n_clusters, seed)`, `predict_labels()`, `get_reliability()`).
- [`src/utils.py`](../src/utils.py): Input sanitization (`NaN`/`Inf` median imputation), masked co-association matrices, Hungarian cluster label alignment (`align_labels`), spectral/hierarchical consensus extraction, internal validity (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`, `Dunn`), external validity (`ARI`, `NMI`, `AMI`, `Purity`), and cluster centroid distance embeddings.

## SpecDual-EC Redesign (`src/newalgo/`, SHA-256 Frozen)
- [`src/newalgo/specdual_ec.py`](../src/newalgo/specdual_ec.py): `SpecDualEC` (`variant='full' | 'noscreen' | 'uniform' | 'euconly'`) implementing winsorized MAD-contrast feature screening, single-pass multi-metric spectral bank (`D_rob`, `D_cos`, top-1,500 `D_spear`, Zelnik-Manor self-tuning mutual-kNN Laplacians, doubly-centered similarity PCA), floored error-weighted consensus, and PAC + Silhouette unknown-$K$ selection.
- [`src/newalgo/baselines_v3.py`](../src/newalgo/baselines_v3.py): 9 standardized comparators supporting both `fixed_k` and `unknown_k`: `sc3_bulk`, `gmm`, `agglomerative`, `kmeans`, `monti_cc`, `safe_hc`, `spectral`, `cohirf`, `hdbscan`.

## NACC Framework & Gap Extensions (`src/nacc/`, `src/extensions_v2/`)
- [`src/nacc/perturbations.py`](../src/nacc/perturbations.py): Six controlled perturbation engines (`additive_noise`, `feature_dropout`, `sample_resampling`, `outliers`, `distribution_shift`, `batch_effect`).
- [`src/nacc/base_clustering.py`](../src/nacc/base_clustering.py): Noise-aware multi-view partition generator cycling across DIVI-style feature gating, Gaussian random projections, additive noise + subsampling, and hybrid views using K-means, Ward, and diagonal GMM.
- [`src/nacc/feature_opt.py`](../src/nacc/feature_opt.py): GA-only, PSO-only, Hybrid GA-PSO, and non-metaheuristic filter optimizers across repeated perturbations.
- [`src/nacc/stability.py`](../src/nacc/stability.py): Aligned per-sample stability $s_i$, normalized entropy $h_i$, Core/Halo/Uncertain taxonomy, and sample reliability matrices $R_m$.
- [`src/nacc/consensus.py`](../src/nacc/consensus.py): Partition error weights $w_m$, weighted co-association $H^+$, weighted dissimilarity $D_H$, and net consensus $\tilde{H}$.
- [`src/nacc/reliability.py`](../src/nacc/reliability.py): 5-axis cluster reliability fingerprint computation across perturbation severities.
- [`src/nacc/validation.py`](../src/nacc/validation.py): Three-tier validation including stratified CV KNN, Random Forest, and RBF SVM downstream probes.
- [`src/nacc/pipeline.py`](../src/nacc/pipeline.py): Unified `NACC` estimator supporting ablations `V1`–`V6`.
- [`src/improvements/__init__.py`](../src/improvements/__init__.py): `NACC_G6_Pareto`, `NACC_G5_BatchDeconfound`, `NACC_G4_AdaptiveOutlier`, `NACC_G7_BootstrapFP`.
- [`src/extensions_v2/`](../src/extensions_v2/): `NACC_Auto`, `NACC_C1_MultiBatch`, `NACC_EstK`, `NACC_Scalable` ($O(n)$ anchor-bipartite NACC), and `NACC_C4_BCaFP`.

## External 60-Dataset Benchmark Pipeline (`experiments/`)
- [`experiments/run_external_60ds.py`](../experiments/run_external_60ds.py): Full 60-cohort runner with live hardware telemetry, BLAS thread pinning, exact execution on $n \le 3{,}000$, and seed-matched $O(n)$ Landmark out-of-sample assignment (`m = 1,500`) strictly when $n > 3{,}000$.
- [`experiments/make_external_60ds_report.py`](../experiments/make_external_60ds_report.py): Aggregates `results/external_60ds_raw.csv` into Intent-to-Cluster rankings, subgroup tables, and Wilcoxon-Holm pairwise tests ([`results/external_60ds_comparison.md`](../results/external_60ds_comparison.md)).
- [`experiments/export_external_60ds_pdf.py`](../experiments/export_external_60ds_pdf.py): Renders 300-DPI figures (`results/figures_60ds/*.png`) and exports [`reports/external_60ds_technical_briefing.pdf`](../reports/external_60ds_technical_briefing.pdf).
