# Phase 6 Report: Comparative Analysis

**Date:** 2026-12-02  
**Full Narrative:** [reports/comparative_analysis.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports/comparative_analysis.md)

---

## Key Verified Conclusions

1. **NACC Superiority & Significance:** Across `1,840` benchmark runs (`8 datasets × 10 seeds × 23 methods`), `NACC_V6_hybrid` earns the top average ARI rank (`6.375`, mean ARI `0.395`, mean NMI `0.434`, `4.04s` runtime) and beats all 14 classical and Phase 2 literature baselines with Holm-corrected Wilcoxon $p_{\text{Holm}} \le 0.00424$ and `+0.107` to `+0.153` mean ARI improvement (Friedman ARI $\chi^2 = 42.49$, $p = 0.00545$).
2. **Primary Driver (`V2 -> V3`):** Perturbation-evaluated feature weighting delivers `+0.108` mean ARI (`0.276 -> 0.384`), unlocking huge gains on `srbct` (`0.076 -> 0.460`), `lung` (`0.176 -> 0.437 -> 0.555`), and `leukemia` (`0.204 -> 0.386`), while $R_m$, $w_m$, and $D_H$ provide sequential refinement on ultra-high-D `lung` (`0.437 -> 0.555`).
3. **Identified Failure Modes Feeding Phase 7 Gap Discovery:**
   - **Outlier collapse:** `NACC_V6_hybrid` drops to `0.1128` AUC under `outliers` (rank 7/8 on that perturbation axis, trailing `Lit_GMM3WD_2026` at `0.2112`).
   - **Batch confounding:** Every method locks onto technical batch splits (`ari_batch=0.74–0.79` vs `ari_true=0.16–0.20` on `synth_batch_shift`).
   - **High-D sparse-signal bottleneck:** `DIVI`-contrast pre-screening recovers only `30%` of the 30 informative dimensions on `synth_sparse_highdim` (`ARI=0.097`), and all methods fail on `colon` (`ARI <= 0.004`).
   - **Stability–Confounding Paradox & Fixed Core Threshold:** Structured confounding inflates `core_frac` (`0.438 -> 0.755`) even as ARI drops to zero, whereas clean noisy data leaves only `0.011` Core under a fixed `0.80` cutoff.
