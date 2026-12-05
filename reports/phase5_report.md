# Phase 5 Report: Experimental Execution, Evaluation & Statistical Testing

**Date:** 2026-12-02  
**Configuration:** [configs/benchmark.yaml](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/configs/benchmark.yaml)  
**Integrity Verification:** Executed `python experiments/verify_results_integrity.py` — `Integrity OK: benchmark_runs=1840, summary=184, robustness=3456, fingerprints=8` (zero NaNs in required metric columns).

---

## 1. Executed Experiments & Generated Artifacts

1. **Main Benchmark (`1,840` runs: `8 datasets × 10 seeds [42..51] × 23 methods`):**
   - Executed via [run_benchmarks.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/experiments/run_benchmarks.py) (`609.1s` wall-clock with 12 seed-level workers; downstream 5-fold stratified CV KNN/RF/SVM run on seeds `42, 43, 44`; peak traced memory measured on seed `42`).
   - Raw output: [benchmark_runs.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/raw/benchmark_runs.csv), [run_metadata.json](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/raw/run_metadata.json).
   - Aggregated summaries: [benchmark_summary.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/benchmark_summary.csv), [ari_by_dataset_mean_std.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/tables/ari_by_dataset_mean_std.csv), [nmi_by_dataset_mean_std.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/tables/nmi_by_dataset_mean_std.csv).
2. **Noise-Response & Perturbation Stress Curves (`3,456` runs: `6 datasets × 6 perturbations × 4 levels [0.0, 0.25, 0.50, 0.75] × 3 seeds × 8 methods`):**
   - Executed via [run_robustness.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/experiments/run_robustness.py) (`687.1s` wall-clock).
   - Outputs: [robustness_curves.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/raw/robustness_curves.csv), [robustness_summary.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/robustness_summary.csv), [robustness_auc_summary.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/tables/robustness_auc_summary.csv).
3. **5-Axis Cluster Reliability Fingerprints (`8` datasets):**
   - Saved in [cluster_fingerprints.json](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/raw/cluster_fingerprints.json).
   - Heterogeneity spreads (`max - min` per-cluster mean Jaccard retention across 5 axes): `lung` (`0.5791`: `C3=0.821` vs `C2=0.242`), `leukemia` (`0.3520`: `C0=0.697` vs `C1=0.345`), `synth_batch_shift` (`0.2113`), `synth_hetero_reliability` (`0.1552`), `colon` (`0.1291`), `srbct` (`0.0911`), `wdbc` (`0.0887`), `synth_sparse_highdim` (`0.0670`).
4. **Statistical Testing & Publication Figures:**
   - Executed via [generate_analysis.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/experiments/generate_analysis.py) and [export_tables.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/experiments/export_tables.py).
   - Friedman omnibus tests ([friedman_summary.json](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/friedman_summary.json)):
     - ARI: $\chi^2 = 42.49$, $p = 0.00545$ (statistically significant across 23 methods).
     - Silhouette: $\chi^2 = 70.85$, $p = 4.87 \times 10^{-7}$.
     - NMI: $\chi^2 = 26.60$, $p = 0.2267$ (non-significant omnibus across 8 datasets due to tie regimes on `colon` and `synth_batch_shift`).
   - Pairwise Wilcoxon + Holm-Bonferroni + Cliff's $\delta$ (`80` paired dataset-seed runs vs `NACC_V6_hybrid`): [statistical_tests.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/statistical_tests.csv).
   - Five publication figures rendered in `results/figures/`: `fig1_method_ranks_ari_nmi.png`, `fig2_ablation_progression.png`, `fig3_robustness_curves.png`, `fig4_cluster_fingerprints.png`, `fig5_runtime_vs_ari.png`.
5. **Diagnostic Probes:** Executed via [run_diagnostics.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/experiments/run_diagnostics.py) -> [diagnostics.json](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/diagnostics.json).

---

## 2. Headline Verified Quantitative Snapshot

| Category | Method | Mean ARI (8 ds) | Mean NMI (8 ds) | Avg Rank (ARI) | Mean Runtime (s) | Mean Peak Mem (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Feature-Opt NACC | `NACC_V6_ga` | **0.398** | **0.440** | 8.375 | 6.402 | 54.78 |
| **Full NACC** | **`NACC_V6_hybrid`** | **0.395** | **0.434** | **6.375** | 4.043 | 54.77 |
| Feature-Opt NACC | `NACC_V6_pso` | 0.394 | 0.438 | 6.625 | 3.978 | 54.77 |
| Best Classical | `GMM` | 0.288 | 0.323 | 9.000 | 0.316 | 7.48 |
| Best Literature | `Lit_SPEC_2026` | 0.271 | 0.295 | 13.000 | 1.718 | 13.65 |
| Classical Baseline | `KMeans` (`NACC_V1`) | 0.269 | 0.300 | 13.438 | 0.324 | 6.97 |

- **Perturbation Robustness AUC (mean across 6 perturbation axes):** `NACC_V6_hybrid` leads overall (`0.2899` vs `Lit_GMM3WD_2026` `0.2663`, `Lit_SDGCA_2024` `0.2660`, `Lit_SPEC_2026` `0.2597`, `KMeans` `0.2560`, `Lit_DIVI_2026` `0.2502`), dominating 5/6 axes (`feature_dropout` `0.4004`, `sample_resampling` `0.3832`, `additive_noise` `0.3186`, `batch_effect` `0.2705`, `distribution_shift` `0.2538`) while **failing severely on `outliers` (`0.1128`)**.

---

## 3. Deviations & Fallbacks Logged

- Seed-level `ProcessPoolExecutor` granularity (`_run_one_dataset_seed` with longest-job-first `lung` scheduling and `--workers 12`) replaced per-dataset worker scheduling in `run_benchmarks.py` to avoid single-worker serialization on `lung` (`p=12,600`), preserving deterministic per-`(dataset, seed)` outputs cleanly. Logged in [deviations.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports/deviations.md).
