# Phase 8 Report: Shortlisted Gap Implementation & Validation

**Date:** 2026-12-02  
**Implementation Plan:** [docs/implementation_plan.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/docs/implementation_plan.md)  
**Validation Runner:** [experiments/run_gap_validation.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/experiments/run_gap_validation.py) (`116.5s` wall-clock)  
**Honest Outcomes Ledger:** [reports/improvements_ledger.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports/improvements_ledger.csv)

---

## 1. Validation Summary Table (`6` Clean Datasets × `5` Seeds + Targeted Stress Suites + `5`-Dataset Bootstrap)

| Gap ID | Class & Module | Primary Validation Result vs. `NACC_V6_hybrid` | Secondary / Failure-Regime Findings | Honest Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **G6** | `NACC_G6_Pareto` ([pareto_feature_opt.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/pareto_feature_opt.py)) | Mean clean ARI **`0.5972`** vs `0.4443` (`+0.1530`, $p = 0.237$); `synth_sparse_highdim` **`1.0000`** (`+0.9342`); `synth_batch_shift` `0.4394` (`+0.2798`); runtime `1.051s` vs `2.118s`. | Degrades correlated/dense datasets (`wdbc` `0.688 -> 0.535`, `leukemia` `0.383 -> 0.289`, `srbct` `0.496 -> 0.457`) due to over-sparse Pareto boundary inclusion. | **`partially_supported`** |
| **G5** | `NACC_G5_BatchDeconfound` ([batch_deconfound.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/batch_deconfound.py)) | Mean clean ARI **`0.5843`** vs `0.4443` (`+0.1401`, Wilcoxon **$p = 0.0394$**); triggers `100%` on `synth_batch_shift` (**`0.1596 -> 1.0000`**) with **`0.000` degradation** (`0%` false triggers) on the other 5 cohorts. | Minimal gain under block-noise `batch_effect` perturbation (`0.2472 -> 0.2541`, $p = 1.0$) because rank-1 SVD gate only deflates global rank-1 batch axes. | **`partially_supported`** |
| **G4+G9** | `NACC_G4_AdaptiveOutlier` ([adaptive_outlier_consensus.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/adaptive_outlier_consensus.py)) | On `outliers` (`5 ds × 3 lvls × 3 seeds = 45` trials), lifts ARI from **`0.0419 -> 0.3747`** (**`+0.3329`**, Wilcoxon **$p = 3.13 \times 10^{-12}$**), beating `Lit_GMM3WD_2026` (`0.438` vs `0.276` at `0.25`). Balances `Core/Halo/Uncertain = 0.496/0.267/0.237`. | On clean data without gross contamination, trimming natural tail points (`35/569` on `wdbc`, `2/72` on `leukemia`) lowers clean ARI slightly (`0.4443 -> 0.4176`, $\Delta = -0.0267, p = 0.0843$). | **`partially_supported`** |
| **G7** | `NACC_G7_BootstrapFP` ([bootstrap_fingerprint.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/improvements/bootstrap_fingerprint.py)) | Produces 200-sample paired bootstrap 95% CIs across 5 axes (`mean CI95 width = 0.1016`, `16.4s–69.0s`). | Detects non-overlapping heterogeneous cluster pairs in **4/5 datasets** (`wdbc`: `[0,1]`; `leukemia`: `[0,1]`; `synth_hetero_reliability`: `[0,2], [1,2]`; `lung`: `[0,3], [1,3], [2,3], [3,4]`) while abstaining appropriately on `srbct` (`spread = 0.0736 < CI width 0.1524`). | **`supported`** |

---

## 2. Verification & Key Takeaway

- **Test Status:** Executed `python -m pytest tests/ -v` covering all `41` unit/integration tests across baselines, NACC ablations, data loader, edge cases, repository metadata, and Phase 8 improvements.
- **No Unconditional Promotion:** None of `G6`, `G5`, or `G4+G9` is unconditionally superior across every clean *and* stressed regime: each exhibits a sharp domain condition (`G6` for high-D sparse multimodal signals, `G5` for rank-1 global batch confounding, `G4+G9` for multivariate outlier contamination) that should remain **opt-in or condition-gated** rather than blindly replacing `NACC_V6_hybrid` defaults. By contrast, `G7` adds statistically principled uncertainty quantification cleanly on top of existing fingerprints without modifying cluster assignments.
