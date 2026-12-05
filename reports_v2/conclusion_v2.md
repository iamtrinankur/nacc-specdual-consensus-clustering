# Revised Final Conclusions (Master Prompt 2)

**Date:** 2026-12-03  
**Evidence Scope:** Pre-registered strict separation between **8 development datasets** (`1,840` runs) and **15 held-out datasets** (`3,450` benchmark runs + `3,456` perturbation runs + `6` fingerprints, combined `n = 23` / `5,290` runs) plus real `bladderbatch` (`57 × 22,283`), unseen stress regimes, `n = 20,000` scaling, and `1,620` Monte Carlo coverage CIs per estimator (`reports_v2/prereg.md`).

---

## Revised Conclusion Point 1 (Statistical Strength & NACC Components)

- **Overall Verdict:** **`not_supported`** for general superiority of `NACC_V6_hybrid` (or GA/PSO feature optimization) over classical and 2024–2026 baselines; **`partially_supported`** specifically for `V5/V6` error-aware + dissimilarity consensus weighting (`w_m + D_H`).
- On development cohorts (`n = 8`), `NACC_V6_hybrid` ranked #1 (`0.3948` ARI, Friedman `p = 0.00545`). **This ranking advantage did NOT generalize to the `15` preregistered held-out cohorts:** under oracle `K`, the omnibus Friedman test is **not significant** (`χ² = 26.40, p = 0.2350` ARI; `p = 0.4537` NMI), and `NACC_V6_hybrid` ranked `11th/23` (`0.2014` ARI), trailing `Spectral` (`0.2637`), `Hierarchical_Ward`/`Lit_SCMax_2025` (`0.2498`), `NACC_V6_filter` (`0.2313`), `Lit_GMM3WD_2026` (`0.2264`), `GMM` (`0.2226`), and `Lit_SDGCA_2024` (`0.2161`). On held-out perturbation curves (`3,456` runs), `Lit_GMM3WD_2026` (`0.1856` AUC) > `StdConsensus_EAC` (`0.1747`) > `NACC_V6_hybrid` (`0.1511`).
- On the **combined cohort (`n = 23`)**, Friedman ARI is non-significant (`χ² = 13.93, p = 0.9038`), zero baseline comparisons survive Holm (`p_Holm = 1.000`), within-dataset seed ICC is `0.62–0.83`, and 80% corrected power would require `n = 110–415` datasets (`>5,000` vs `Spectral`).
- **Component Ablation (`n = 23`):** `V2 -> V3` (`GA/PSO`) failed to generalize (`-0.0089` held-out ARI), `V4` (`R_m` stability) was neutral (`-0.0005` combined ARI), and **only the `V6`-vs-`V4` weighted-consensus step (`w_m + D_H`) survived dataset-level Holm correction** (`Δ = +0.0139`, `20W/1T/2L`, `p_raw = 0.000295`, `p_Holm27 = 0.00796`, `p_Holm54 = 0.0159`, `blocked_boot_p = 0.0005`). `V6_hybrid` is statistically equivalent to `V6_ga`, `V6_pso`, and **`NACC_V6_filter`** (`0.2711` combined ARI, `0.3315` NMI); any recommendation to use **`NACC_V6_filter`** over `V6_hybrid` is **exploratory** because it was chosen post-hoc after seeing held-out results.

## Revised Conclusion Point 4 (Extension Verdicts & `NACC_Auto`)

- **`NACC_G7_BootstrapFP` (`G7`):** **`supported` strictly as a descriptive conditional CI** (`6/6` held-out cohorts show disjoint tight-vs-fragile cluster intervals), **NOT as a calibrated frequentist 95% population CI** (Part C4 proves fixed-fit G7 achieves only `62.8%` overall coverage across `1,620` MC intervals, dropping to `20.0%` at `n = 60, sigma = 0.5`). Use `Refit_Percentile` (`95.6%` overall coverage) when population inference is required.
- **`NACC_Auto` (B1+B2 Regime Selector):** **`partially_supported`**. Froze cleanly from dev (`0%` false triggers on 6 dense dev cohorts) and prevented clean-cohort regressions on `10/15` held-out datasets (`0.2737` vs `0.1971`, `Δ = +0.0767`, `p_Holm_ds = 0.701`, secondary `p_Holm_run = 0.0087`), achieving `100%` hit rate (`+0.2143`, `p_Holm_run = 5.29e-6`) on held-out outliers (`0.05–0.35`) and `+0.441` on sparse signals (`n_inf = 10..80`), yet inherited an `85.2%` miss rate on non-rank-1 batch stress and failed `block_3batch`, `multifactor_4batch`, and `bladderbatch`.
- **`NACC_G4_AdaptiveOutlier` (`G4+G9`):** **`partially_supported`** (`+0.2153` on held-out outliers and `+0.340` on `0.05–0.35` unseen outliers; hurts clean `dlbcl`, `p_Holm_ds = 0.500–0.701`).
- **`NACC_G6_Pareto` (`G6`):** **`partially_supported`** (`0.474 -> 1.000` on `t_3` high-D and `0.840` on sparse cohorts; collapses `-0.230` on clean dense `mll`, justifying conditional gating via `NACC_Auto`).
- **`NACC_G5_BatchDeconfound` (`G5`):** **`partially_supported`** (resolves rank-1 and `nonlinear_warp_batch` [`0.947`], but fails completely on multi-factor/block batch and real `bladderbatch`).

## Revised Open-Gaps Summary (Parts B & C)

| Gap | Status After Master Prompt 2 | Verdict | Remaining Unresolved Gap |
| :--- | :--- | :--- | :--- |
| **B1/B2 (`NACC_Auto`)** | Clean-safe on `10/15` held-out sets; `100%` outlier detection | `partially_supported` | Multi-factor / correlated real batch detection |
| **C1 (`NACC_C1_MultiBatch`)** | Solves unseen `block` (`1.000`) & `multifactor` (`0.998`); `0%/6.7%` clean triggers | `partially_supported` | Correlated real batch/subtype confounding (`bladderbatch`: `0.308`) |
| **C2 (`NACC_EstK`)** | `0` ARI/NMI loss (`0.211->0.220` ARI, `0.295` NMI) without oracle `K` | `partially_supported` | `k_nacc` (`26.1%` exact `K`) trails `k_silhouette` (`47.8%`) |
| **C3 (`NACC_Scalable`)** | `n = 20,000` in `14.18s / 1.51 GB`; `p = 0.813` vs exact | `supported` *(engineering)* | None (`G2` already addressed in prior literature) |
| **C4 (G7 Coverage Audit)** | Exposed `62.8%` G7 under-coverage; `Refit_Percentile` achieves `95.6%` | `not_supported` (G7 cov) / `supported` (audit+fix) | Sub-quadratic fast refit intervals for heavy GA/PSO wrappers |
