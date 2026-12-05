# Phase 8 Implementation Plan: Shortlisted Gap Validation

Based on [gaps/ranking.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/gaps/ranking.md), this plan specifies modular implementations and controlled validation protocols for the top 4 shortlisted gaps under [src/improvements/](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/__init__.py).

## 1. Modules & Unified Interfaces (`ClusteringMethod`)

| Gap ID | Module & Class | Target Failure Mode | Mechanism |
| :--- | :--- | :--- | :--- |
| **G6** | [pareto_feature_opt.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/pareto_feature_opt.py) — `NACC_G6_Pareto` | High-D sparse recovery (`synth_sparse_highdim` ARI `0.097`, recall `0.30`) | Complementary statistical priors (`DIVI`, winsorized Bimodality Coefficient, 1D Otsu ratio) + max-normalized screening + non-dominated Pareto front consensus weighting with coverage guard. |
| **G5** | [batch_deconfound.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/batch_deconfound.py) — `NACC_G5_BatchDeconfound` | Technical batch capture (`synth_batch_shift` ARI `0.163`, `batch_effect` collapse) | Unsupervised rank-1 SVD confounder detector ($v_1/v_2$, loading PR, residual `WinsorBC` CH/Silhouette gain) that deflates dense batch components only when separation strictly increases. |
| **G4+G9** | [adaptive_outlier_consensus.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/adaptive_outlier_consensus.py) — `NACC_G4_AdaptiveOutlier` | `outliers` AUC collapse (`0.1128`) & fixed `0.80` Core scarcity (`1.1%` Core) | Multivariate $k$-NN MAD outlier shielding ($z > 3.0$) during optimization/consensus + centroid reassignment + distribution-calibrated Core/Halo cutoffs. |
| **G7** | [bootstrap_fingerprint.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/bootstrap_fingerprint.py) — `NACC_G7_BootstrapFP` | Deterministic cluster fingerprints lack error bars | Paired sample-bootstrap 95% CIs across all 5 axes + pairwise non-overlapping CI heterogeneity distinguishability matrix. |

## 2. Controlled Validation Protocol (`experiments/run_gap_validation.py`)

1. **Multi-Dataset Clean Benchmark (`6 datasets × 5 seeds [42..46]`):** Evaluate each improvement one by one against unimproved `NACC_V6_hybrid` and Phase 2/classical baselines (`KMeans`, `GMM`, `Lit_GMM3WD_2026`, `Lit_SPEC_2026`, `Lit_DIVI_2026`) on `wdbc`, `leukemia`, `srbct`, `synth_sparse_highdim`, `synth_batch_shift`, and `synth_hetero_reliability`.
2. **Targeted Perturbation Validation (`4 datasets × 3 seeds` on `outliers` & `batch_effect` at `[0.25, 0.50, 0.75]`):** Test `NACC_G4_AdaptiveOutlier` and `NACC_G5_BatchDeconfound` directly on the stress regimes where NACC failed in Phase 5.
3. **Bootstrap Calibration & Uncertainty Audit (`G7`):** Measure 95% CI coverage/widths and statistically separable cluster pairs on `srbct`, `leukemia`, `wdbc`, `synth_hetero_reliability`, and `lung`.
4. **Honest Hypothesis Accounting ([reports/improvements_ledger.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports/improvements_ledger.csv)):** Record exact paired deltas ($\Delta\text{ARI}$, $\Delta\text{NMI}$, Wilcoxon $p$-values), compute costs, and verdict (`supported`, `partially_supported`, `not_supported`, or `inconclusive`).
