# Noise-Aware Consensus Clustering (NACC): Final Technical Research Report

**Date:** 2026-12-03  
**Project Status:** Phases 1–9 (Development, `n = 8`) + Master Prompt 2 Held-Out Strengthening & Open Gaps (`n = 15` Held-Out / `n = 23` Combined) Executed & Verified  
**Core Environment:** Python `3.11.0`, NumPy `2.4.6`, SciPy `1.17.1`, pandas `3.0.1`, scikit-learn `1.9.0`, Matplotlib `3.11.2`, pytest `9.1.1` (`results/raw/run_metadata.json`, `results_v2/raw/run_metadata_v2.json`).

---

## Executive Summary

**Research Question:** *How do clusters behave under realistic multi-axis noise, high-dimensional sparsity, subsampling, and technical-shift perturbations, and can noise-aware consensus clustering simultaneously improve clustering quality, expose sample stability, and characterize per-cluster reliability?*

Across **`5,296` development runs** (`1,840` main benchmark runs + `3,456` perturbation curves on `8` development cohorts), **`635` Phase 8 runs**, **`6,912` preregistered held-out runs** (`3,450` benchmark runs + `3,456` perturbation curves + `6` fingerprints on `15` held-out cohorts), **`Part B/C` validation suites** (`NACC_Auto`, `bladderbatch`, `n = 20,000` scaling, and `1,620` Monte Carlo coverage intervals/method), and **`74` verified literature sources** (`61` in Phases 2–7 + `13` in Part C; `61 VERIFIED`, `13 VERIFIED_METADATA_ONLY`, `0 UNVERIFIED`), this project establishes four concrete, held-out-verified conclusions:

1. **Non-Generalization of Development Ranking Advantage & Single Surviving Consensus Step:** On the `8` development datasets (`10` seeds), `NACC_V6_hybrid` ranked #1 (`6.375` avg rank; `0.3948` mean ARI, `0.4345` NMI; Friedman ARI `χ² = 42.49, p = 0.00545, n = 8`), though even at `n = 8` no pairwise baseline comparison survived Holm correction (`p_Holm ≥ 0.1719` at `n = 8`; significance `p_Holm ≤ 0.00424` appeared only at non-independent run level `n = 80`). **Critically, that ranking advantage did NOT generalize to the `15` preregistered held-out datasets:** under oracle `K`, omnibus Friedman differences vanished on both the **`15` held-out datasets (`χ² = 26.40, p = 0.2350`)** and the **combined `n = 23` cohort (`χ² = 13.93, p = 0.9038`)**. On held-out cohorts, `NACC_V6_hybrid` dropped to `11th/23` (`0.2014` ARI, rank `12.30`) behind `Spectral` (`0.2637`, rank `7.30`), `Hierarchical_Ward`/`Lit_SCMax_2025` (`0.2498`), `NACC_V6_filter` (`0.2313`), and our re-implementation of `Lit_GMM3WD_2026` (`0.2264`), and zero comparisons against the 14 baselines survived Holm correction at `n = 23` (`p_Holm = 1.000`). Component ablation across `n = 23` confirms that GA/PSO feature optimization (`V2 -> V3_hybrid`) lost `-0.0089` ARI on held-out sets; **only the `V6`-vs-`V4` error-aware + dissimilarity weighted-consensus step (`w_m + D_H`) survived dataset-level Holm correction** (`ΔARI = +0.0139`, `20W/1T/2L`, `p_raw = 0.000295`, `p_Holm(m=27) = 0.00796`, `p_Holm_global(m=54) = 0.0159`). Because `NACC_V6_filter` achieved the highest combined ARI (`0.2711`) and NMI (`0.3315`) without GA/PSO overfitting, we flag **`NACC_V6_filter` purely as an exploratory recommendation**—it was selected post-hoc after observing held-out results rather than pre-registered.
2. **NACC Exposes Intra-Clustering Reliability Heterogeneity (`G7` Descriptive Only):** Five-axis perturbation fingerprints uncover wide per-cluster retention spreads missed by scalar ARI/Silhouette (`lung` spread `0.5791`: `C3 = 0.8211` vs `C2 = 0.2420`; `leukemia` spread `0.3520`: `C0 = 0.6974` vs `C1 = 0.3454`; `synth_hetero_reliability` spread `0.1552`) (`results/raw/cluster_fingerprints.json`). Disjoint tight-vs-fragile 95% intervals generalize to `6/6` held-out cohorts, **but Part C4 Monte Carlo auditing proves `G7` fixed-fit intervals cover only `62.8%` of true population retention** (`20.0%` at `n = 60, sigma = 0.5`); `G7` is therefore valid **only as a descriptive within-sample interval**, whereas `Refit_Percentile` (`95.6%`) is required for frequentist coverage.
3. **Empirically Exposed Failure Regimes:** Stress and diagnostic runs isolate four weaknesses in baseline NACC: (i) **`outliers` collapse** (`0.1128` dev AUC, `0.0385` held-out AUC vs `0.1671`–`0.2112` for our re-implementation of `Lit_GMM3WD_2026`); (ii) **technical batch capture** on `synth_batch_shift` (`ARI = 0.163`, `ari_batch = 0.74–0.79`) and multi-factor/block batch collapse; (iii) **high-D sparse / heavy-tailed signal dropout** on `synth_sparse_highdim` (`ARI = 0.097`, `top30_true_recall = 0.30`) and `synth_highdim_tnoise` (`0.083` vs `NACC_V6_filter = 0.474`); and (iv) **spurious-factor consensus lock-on (stability–validity inversion)**, where `mean_stability` rises (`0.7476 → 0.8781`) as ARI collapses (`0.4418 → -0.0042`).
4. **Regime-Gated Extensions & Open-Gap Advances (`partially_supported`):** While Phase 8's **`NACC_G6_Pareto`**, **`NACC_G5_BatchDeconfound`**, and **`NACC_G4_AdaptiveOutlier`** act as **partially supported mechanism demonstrations** (`synth_sparse_highdim`: `0.0658 → 1.0000`; `synth_batch_shift`: `0.1596 → 1.0000`; dev `outliers`: `0.0419 → 0.3747`), Part B's frozen label-free gate **`NACC_Auto`** (`partially_supported`) spares `10/15` held-out clean sets (`0.2737` vs `0.1971`, `p_Holm_ds = 0.701`) and hits `100%` of held-out `outliers` (`0.0013 -> 0.2156`) yet misses `85.2%` of batch stress. In Part C, **`NACC_C1_MultiBatch`** (`partially_supported`) fixes unseen synthetic multi-factor (`0.9975`) and block (`1.0000`) batches but misses real `bladderbatch` (`0.3083`); **`NACC_EstK`** (`partially_supported`) avoids ARI/NMI loss without oracle `K` while trailing `Silhouette` on exact `K` (`26.1%` vs `47.8%`); and **`NACC_Scalable`** (`supported` engineering integration) scales linearly to `n = 20,000` (`14.18s`, `1.51 GB`).

---

## 1. Specification & Design Decisions (Phase 1)

Starting from the four-page source screenshots in `NACC_Recent_Research_Papers_2025_2026.pdf/`, all 14 methodology sections and 13 underspecified operational details (`D1`–`D13`) were formalized in `docs/nacc_spec.md`:
- **Pipeline Ordering (`D5`):** Generate initial probe ensemble → optimize continuous feature weights `W ∈ [0, 1]^p` across repeated noisy/dropped views via Hybrid GA-PSO (`F(W) = 0.40·Stability + 0.25·Separation - 0.25·NoiseSensitivity - 0.10·FeatureComplexity`) → generate `M = 24` multi-view base partitions (DIVI-gated, random projection, noise+subsample, hybrid views using K-means, Ward, diagonal GMM) → compute aligned sample stability & Core/Halo/Uncertain reliability matrices `R_m` (`0.80 / 0.50` default cutoffs) → compute partition error weights `w_m` and masked weighted consensus `H_net = clip(H⁺ - α·D_H, 0, ∞)` → spectral/average-linkage consensus extraction → 5-axis reliability fingerprint & 3-tier validation.

### Experimental Protocol & Label-Hygiene Attestation
1. **Zero Label Leakage in `F(W)` and Threshold Tuning:** Ground-truth labels `y` are **never** passed to `model.fit(...)` or any component inside `src/nacc/` or `src/improvements/` (`y_true` does not appear anywhere in optimization, stability, batch-detection, or outlier-gating source files). Inside `evaluate_feature_objective` (`src/nacc/feature_opt.py`), internal `clean_labels` are generated purely unsupervisedly via `KMeans` on `X_act`. Likewise, Core/Halo cutoffs (`0.80 / 0.50` defaults in `src/nacc/stability.py`, quantile/dispersion rules in `src/improvements/adaptive_outlier_consensus.py`), rank-1 SVD gating (`src/improvements/batch_deconfound.py`), and `DIVI`/`WinsorBC`/`Otsu1D` priors (`src/improvements/pareto_feature_opt.py`) operate exclusively on unlabeled standardized inputs `X`.
2. **Oracle Cluster Count (`K`):** All 23 benchmark methods and all Phase 8 extensions received the exact ground-truth cluster count `K = |unique(y)|` via `n_clusters=k` in `experiments/run_benchmarks.py`, `experiments/run_robustness.py`, and `experiments/run_gap_validation.py`. Ground-truth `y` is used strictly post-hoc for external metrics (`ARI`, `NMI`, `AMI`, `Purity`) and downstream supervised CV probes.

---

## 2. Literature Synthesis & Re-Implemented Comparators (Phase 2 + Phase 7 Audit)

A verification audit collected **`54` initial Phase 2 papers** (`43 VERIFIED`, `11 VERIFIED_METADATA_ONLY`) plus **`7` verified Phase-7 gap-audit papers** (`F17`–`F19`, `E26_12`–`E26_14`, `L26_16`), totaling **`61` verified papers** (`50 VERIFIED` with full open abstracts, `11 VERIFIED_METADATA_ONLY` with paywalled abstracts explicitly left undisclosed, `0 UNVERIFIED`) across `Archived/Foundational` (19), `Late 2025` (12), `Early 2026` (14), and `Late 2026` (16) in `literature/papers.csv`, `literature/review.md`, and `literature/bibliography.bib`.
- Resolved the specification's *"DIVI-style feature gating"* as Chen (Apr 2026, `arXiv:2604.06864`).
- Under the unified API (`src/base.py`), we evaluated 7 classical baselines plus **our re-implementations of 7 literature baselines** (`src/baselines/literature.py`): `Lit_LWEC_2018` (Huang et al. 2018), `Lit_SDGCA_2024` (Zhang et al. 2024), `Lit_GPEC_2025` (Zhang et al. 2025), `Lit_SCMax_2025` (Zhang et al. 2025; note: fixed-`K` evaluation yields the same Ward cut as `Hierarchical_Ward`), `Lit_DIVI_2026` (Chen 2026), `Lit_GMM3WD_2026` (Ma & Li 2026), and `Lit_SPEC_2026` (Liu et al. 2026).

---

## 3. Datasets & Preprocessing (Phase 3)

Eight clean standardized cohorts (zero missing values, zero constant columns removed, `StandardScaler`) were verified from scratch in `data/dataset_summary.json` and `data/README.md`:
- **Real Biomedical (5):** `wdbc` (`569 × 30, K=2`), `leukemia` (`72 × 7,129, K=2`), `colon` (`62 × 2,000, K=2`), `srbct` (`83 × 2,308, K=4`), `lung` (`203 × 12,600, K=5`).
- **Controlled Synthetic (3):** `synth_sparse_highdim` (`180 × 500, K=4`, 30 true informative features), `synth_batch_shift` (`240 × 300, K=3`, 2 technical batches), `synth_hetero_reliability` (`210 × 200, K=3`, graded cluster dispersion + 8 boundary/outlier points).

---

## 4. Main Benchmark, Ablations & Statistical Tests (Phases 5–6)

Omnibus Friedman test across `8` datasets × `23` methods (`results/aggregated/friedman_summary.json`): **ARI** `χ² = 42.49, p = 0.00545`; **Silhouette** `χ² = 70.85, p = 4.87×10⁻⁷`; **NMI** `χ² = 26.60, p = 0.2267`.

Table 1 reports clustering quality and **both** the primary paired Wilcoxon/Holm test (`n = 8` dataset means, `results/aggregated/statistical_tests_dataset_level.csv`) and the secondary run-level test (`n = 80` paired dataset-seed runs, non-independent within dataset, `results/aggregated/statistical_tests.csv`). Runtime and peak memory appear separately in Table 2 so columns do not wrap excessively.

| Method *(Lit = our re-impl.)* | Mean ARI (NMI) | Avg Rank (`n=8` W/T/L) | `p_raw` / `p_Holm` (`n=8` ds) | Sec. `p_Holm` (`n=80` runs) |
| :--- | :---: | :---: | :---: | :---: |
| `NACC_V6_ga` | **0.3982** (**0.4404**) | 8.375 (4/0/4) | `0.6406` / `1.0000` | `1.0000` |
| **`NACC_V6_hybrid`** *(ref)* | **0.3948** (**0.4345**) | **6.375** (*ref*) | *reference* | *reference* |
| `NACC_V6_pso` | 0.3938 (0.4379) | 6.625 (4/0/4) | `0.8438` / `1.0000` | `1.0000` |
| `NACC_V5_hybrid` | 0.3862 (0.4305) | 7.375 (6/0/2) | `0.1094` / `1.0000` | `0.0049` |
| `NACC_V3_hybrid` | 0.3843 (0.4306) | 7.313 (5/0/3) | `0.3125` / `1.0000` | `0.2189` |
| `NACC_V4_hybrid` | 0.3807 (0.4250) | 8.688 (8/0/0) | `0.0078` / `0.1719` | `0.0049` |
| `NACC_V6_filter` | 0.3457 (0.4041) | 10.375 (5/0/3) | `0.3125` / `1.0000` | `0.0353` |
| `GMM` | 0.2879 (0.3226) | 9.000 (5/0/3) | `0.3125` / `1.0000` | `0.0042` |
| `Spectral` | 0.2797 (0.3213) | 14.500 (7/0/1) | `0.0781` / `1.0000` | `6.6e-05` |
| `NACC_V2` | 0.2761 (0.3064) | 12.375 (6/0/2) | `0.1094` / `1.0000` | `0.00015` |
| `Lit_SPEC_2026` *(re-impl.)* | 0.2707 (0.2946) | 13.000 (6/0/2) | `0.0781` / `1.0000` | `9.2e-05` |
| `Lit_DIVI_2026` *(re-impl.)* | 0.2696 (0.3010) | 12.500 (6/0/2) | `0.1953` / `1.0000` | `0.0016` |
| `KMeans` (`NACC_V1`) | 0.2690 (0.2996) | 13.438 (6/0/2) | `0.1094` / `1.0000` | `7.5e-05` |
| `Lit_GMM3WD_2026` *(re-impl.)* | 0.2535 (0.2899) | 16.250 (7/0/1) | `0.0547` / `1.0000` | `2.1e-06` |
| `Hierarchical_Ward` | 0.2414 (0.2886) | 16.938 (7/0/1) | `0.0391` / `0.8203` | `1.5e-07` |
| `Lit_SCMax_2025` *(re-impl.)* | 0.2414 (0.2886) | 16.938 (7/0/1) | `0.0391` / `0.8203` | `1.5e-07` |

- **Runtime & Peak Memory Summary (Seed 42 Peak Mem / Mean Runtime):** `Spectral` (`0.04s / 3.52 MB`), `Hierarchical_Ward` (`0.09s / 3.85 MB`), `GMM` (`0.32s / 7.48 MB`), `KMeans`/`NACC_V1` (`0.32s / 6.97 MB`), `Lit_SCMax_2025` (`0.69s / 14.15 MB`), `NACC_V2` (`1.45s / 55.18 MB`), `Lit_SPEC_2026` (`1.72s / 13.65 MB`), `NACC_V6_filter` (`2.08s / 54.76 MB`), `Lit_GMM3WD_2026` (`2.79s / 9.19 MB`), `Lit_DIVI_2026` (`3.16s / 10.96 MB`), `NACC_V4_hybrid` (`3.76s / 54.78 MB`), `NACC_V3_hybrid` (`3.80s / 55.22 MB`), `NACC_V6_pso` (`3.98s / 54.77 MB`), `NACC_V6_hybrid` (`4.04s / 54.77 MB`), `NACC_V5_hybrid` (`4.11s / 55.21 MB`), `NACC_V6_ga` (`6.40s / 54.78 MB`).
- **Ablation & Metric Insights:** `V2 → V3` drives the main improvement (`+0.1082` mean ARI), while `V4`–`V6` stack gains on `lung` (`0.437 → 0.485 → 0.511 → 0.555`). Full-space Silhouette decreases (`0.1200 → 0.1013`) as ARI rises because high-D noise axes dominate full-space Euclidean geometry. Downstream CV accuracy (`KNN 0.8639–0.8695`, `RF 0.9530–0.9577`, `SVM 0.9269–0.9277`) sits near ceiling (`+0.0023` to `+0.0043` KNN gain from cluster-distance augmentation).
- **Perturbation Curves (`3,456` runs):** `NACC_V6_hybrid` leads overall AUC (`0.2899` vs `0.2663` for our `Lit_GMM3WD_2026` re-implementation), ranking #1 on `feature_dropout` (`0.4004`), `sample_resampling` (`0.3832`), `additive_noise` (`0.3186`), `batch_effect` (`0.2705`), and `distribution_shift` (`0.2538`), while failing on `outliers` (`0.1128` AUC, `7/8` tested methods) and exhibiting **spurious-factor consensus lock-on** (`mean_stability` rising `0.7476 → 0.8781` as ARI falls `0.4418 → -0.0042` under dominant shift/outlier perturbations).

---

## 5. Gap Discovery, Verification & Phase 8 Validation (Phases 7–8)

### Reconciling Phase 5 Reference ARI (`0.3948`) vs. Phase 8 Reference ARI (`0.4443`)
The baseline `NACC_V6_hybrid` reference mean shifts from **`0.3948`** (Phase 5) to **`0.4443`** (Phase 8) solely because of cohort and seed scope—with **identical** algorithm parameters (`n_partitions=24, pop_size=8, n_iters=6, alpha_dissim=0.50`):
- **All 8 datasets × 10 seeds (`[42..51]`):** `0.3948` (includes near-random `colon = -0.009` and `lung = 0.555`).
- **Same 6 clean Phase-8 datasets × 10 seeds (`[42..51]`):** `0.4355` (`wdbc`, `leukemia`, `srbct`, `synth_sparse_highdim`, `synth_batch_shift`, `synth_hetero_reliability`; omitting `colon` and deferring `lung` to the `G7` fingerprint audit).
- **Same 6 clean Phase-8 datasets × seeds `[42..46]`:** **`0.4443`** in Phase 5 (`benchmark_runs.csv`) and **`0.4443`** in Phase 8 (`gap_validation_clean.csv`).

### Shortlisted Gap Validation & Multiple-Testing Correction
External search audit (`gaps/verification_log.md`) disqualified `G1` (`arXiv:2604.03488`, Apr 2026; Nath, Hur & Allen, `arXiv:2606.00436`, Jun 2026 announcement cycle, `v1` 29 May / `v2` 6 Nov 2026) and `G2` (`YACHT`, `DREAM`, `FastEnsemble`) as already addressed, prioritizing 4 gaps (`gaps/ranking.md`). Table 3 reports **Holm-Bonferroni adjusted `p`-values across all `m = 5` comparative endpoints** (`results/aggregated/gap_validation_corrected_stats.csv`).

| Extension (Gap) | Suite (Unit) | `ΔARI` vs `V6_hybrid` | Dataset `p_raw` / `p_Holm` | Sec. Run `p_raw` / `p_Holm` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `NACC_G6_Pareto` (`G6`) | Clean (`n=6` ds, `30` runs) | `+0.1530` | `1.0000` / `1.0000` | `0.2369` / `0.4738` | `partially_supported` |
| `NACC_G5_BatchDeconfound` (`G5`) | Clean (`n=6` ds, `30` runs) | `+0.1401` | `1.0000` / `1.0000` | `0.0394` / `0.1574` | `partially_supported` |
| `NACC_G5_BatchDeconfound` (`G5`) | `batch_effect` (`n=5` ds, `45` runs) | `+0.0069` | `1.0000` / `1.0000` | `1.0000` / `1.0000` | `not_supported` |
| `NACC_G4_AdaptiveOutlier` (`G4+G9`) | Clean (`n=6` ds, `30` runs) | `-0.0267` | `0.5000` / `1.0000` | `0.0843` / `0.2529` | Clean trade-off |
| `NACC_G4_AdaptiveOutlier` (`G4+G9`) | `outliers` (`n=5` ds, `45` runs) | **`+0.3329`** | `0.0625` / `0.3125` | `3.13e-12` / **`1.56e-11`** | `partially_supported` |
| `NACC_G7_BootstrapFP` (`G7`) | 5-ds audit (`200` resamples) | `0.0000` | N/A *(descriptive CIs)* | Disjoint CIs in `4/5` ds | **`supported`** |

**Extension Mechanism Notes & Trade-offs:**
- **`NACC_G6_Pareto` (`G6`):** Mechanism demonstration lifted `synth_sparse_highdim` ARI `0.0658 → 1.0000`, yet degraded dense biomedical cohorts (`wdbc -0.1536`, `leukemia -0.0940`, `srbct -0.0391`).
- **`NACC_G5_BatchDeconfound` (`G5`):** Mechanism demonstration lifted rank-1 `synth_batch_shift` ARI `0.1596 → 1.0000` (`100%` trigger rate, `0%` false triggers across 5 non-batch cohorts), while remaining invariant on block-structured `batch_effect` stress (`+0.0069`).
- **`NACC_G4_AdaptiveOutlier` (`G4+G9`):** Mechanism demonstration lifted 45-run `outliers` stress ARI `0.0419 → 0.3747` and balanced clean Core fraction (`0.4396 → 0.4963`), at a clean-regime tail-trimming cost (`wdbc -0.0711`, `leukemia -0.0945`).
- **`NACC_G7_BootstrapFP` (`G7`):** Descriptive 95% within-sample bootstrap intervals (`mean width = 0.1016`) separated heterogeneous clusters in `4/5` cohorts (`wdbc`, `leukemia`, `synth_hetero_reliability`, `lung`) while abstaining cleanly on `srbct`.

---

## 6. Limitations & Practical Guidance

See `docs/limitations.md` for `O(n²)` scaling (`C3` `NACC_Scalable`), oracle-vs-estimated `K` behavior (`C2` `NACC_EstK`), `colon` noise floor (`ARI ≤ 0.004`), and baseline re-implementation boundaries. In light of the `15`-dataset held-out evaluation (`Appendices B–D`):
- **Default Backbone Selection:** NACC's rank-#1 advantage on the `8` development datasets did **not** generalize to the `15` held-out datasets (`Friedman p = 0.2350` held-out; `p = 0.9038` combined across `n = 23`), and GA/PSO feature optimization (`V3_hybrid`) lost `-0.0089` ARI on held-out cohorts. Across all `23` datasets, **only the `V6`-vs-`V4` weighted-consensus step (`w_m + D_H`) survived Holm correction (`p_Holm27 = 0.0080`)**. Accordingly, `NACC_V6_hybrid` should **not** be treated as a general default over simpler baselines (`Spectral` led held-out cohorts at `0.2637` ARI). Instead, **`NACC_V6_filter`** (quantile contrast filtering + `w_m + D_H` consensus, `0.2711` combined ARI / `0.2313` held-out) is suggested **purely as an exploratory option**—because it was selected post-hoc after viewing held-out results rather than pre-registered.
- **Extensions & Uncertainty Intervals:** When clustering without known outliers, sparse noise, or batch structure, **`NACC_Auto`** guards clean dense cohorts (`10/15` untouched) while shielding extreme outliers (`100%` hit rate), and **`NACC_C1_MultiBatch`** handles synthetic rank-`k`/block batches (`0.9975`–`1.0000` ARI), though real multi-batch confounding (`bladderbatch`, `0.3083`) remains open. Pair with **`NACC_G7_BootstrapFP`** strictly for **descriptive within-sample intervals** (`62.8%` population coverage), or **`Refit_Percentile`** (`95.6%`) when frequentist population coverage is required; use **`NACC_Scalable`** (`C3`) for `n > 2,000`.

---

## Appendix A: Gap Discovery, Verification, and Extensions

### A.1. Method of Gap Discovery and Verification

Candidate gaps were identified from three verified project sources. First, the Noise-Aware Consensus Clustering (NACC) specification (`reports/phase1_report.md`) revealed fixed heuristics including `(q90 - q10) / mad` feature initialization, four-term objective scalarization (`λ₁–λ₄`), static Core/Halo cutoffs (`0.80 / 0.50`), confounding sensitivity, and point-valued cluster reliability profiles. Second, Phase 2 initially audited 54 papers (`43 VERIFIED`, `11 VERIFIED_METADATA_ONLY`) across four time buckets—`Archived/Foundational` (16), `Late 2025` (12), `Early 2026` (11), and `Late 2026` (15)—which expanded during the Phase 7 citation audit to `54 + 7 = 61` verified papers (`50 VERIFIED`, `11 VERIFIED_METADATA_ONLY`, `0 UNVERIFIED`) in `literature/papers.csv`, `literature/bibliography.bib`, and `literature/review.md`. Third, Phase 5 and Phase 6 evaluations (`1,840` benchmark runs, `3,456` perturbation curves, `8` fingerprints, and `3` diagnostic probes in `reports/comparative_analysis.md` and `results/aggregated/diagnostics.json`) exposed concrete failure regimes.

In `gaps/verification_log.md`, ten search queries (`Q1`–`Q10`) were executed across the arXiv API (`export.arxiv.org`), OpenAlex (`api.openalex.org`), Crossref, and web search covering conformal clustering sets (`Q1`), batch-invariant consensus (`Q2`), Pareto/metaheuristic UFS (`Q3`, `Q9`), three-way/core-halo consensus (`Q4`), sample abstention (`Q5`), multimodality/dip and kurtosis/bimodality priors (`Q6`, `Q10`), scalable anchor consensus (`Q7`), and stability fingerprints (`Q8`). Each candidate received one of three classifications: **Already Addressed** (solved in retrieved literature), **Partially Addressed** (related methods exist, yet tested NACC gaps remain), or **Genuinely Unresolved**—strictly meaning *unresolved in the literature as searched*, not proven novel.

---

### A.2. Complete Candidate Gap Table (`G1`–`G9`)

Table A.1 lists all nine candidate gaps from `gaps/candidates.md` and `gaps/verification_log.md`. **G1 and G2 are already addressed and are NOT claimed as contributions.** Detailed verification evidence follows the table so columns remain readable without truncation.

| ID | Candidate Gap | Classification | Scope Decision |
| :--- | :--- | :--- | :--- |
| **G1** | Conformal prediction sets / coverage for cluster labels | Already Addressed | Excluded *(Not claimed)* |
| **G2** | Scalable O(n) anchor/hypergraph consensus | Already Addressed | Excluded *(Not claimed)* |
| **G3** | Joint partition weights `w_m` & sample stability `R_m` | Partially Addressed | Not shortlisted |
| **G4** | Perturbation-calibrated adaptive Core/Halo cutoffs | Partially Addressed | Shortlisted (#3, with `G9`) |
| **G5** | Unsupervised batch-deconfounded consensus (no labels) | Partially Addressed | Shortlisted (#2) |
| **G6** | Multimodal priors + Pareto GA/PSO feature optimization | Partially Addressed | Shortlisted (#1) |
| **G7** | 5-axis reliability fingerprints with bootstrap intervals | Genuinely Unresolved | Shortlisted (#4) |
| **G8** | Stability-weighted downstream supervision | Partially Addressed | Not shortlisted |
| **G9** | Outlier-shielded consensus & stability-inversion guard | Partially Addressed | Merged into #3 (`G4+G9`) |

**Evidence & Literature Citations (`G1`–`G9`):**
- **G1 (Already Addressed):** Solved by Hur, Nath & Allen (`arXiv:2604.03488`, Apr 2026) and Nath, Hur & Allen (*Weighted Conformal Clustering*, `arXiv:2606.00436`, Jun 2026 arXiv announcement cycle; `v1` submitted 29 May 2026, `v2` revised 6 Nov 2026) (`Q1`).
- **G2 (Already Addressed):** Solved by `YACHT` (IJCAI 2025, `10.24963/ijcai.2025/750`), `DREAM` (*IEEE TKDE*, Jul 2026, `10.1109/tkde.2026.3710223`), and `FastEnsemble` (*PLOS Complex Syst.*, Oct 2025, `10.1371/journal.pcsy.0000069`) (`Q7`).
- **G3 (Partially Addressed):** `LWEC` (2018), `SDGCA` (`arXiv:2411.00904`), `GPEC` (`arXiv:2506.02053`), `ECM-RCL` (*Electronics*, Dec 2025, `10.3390/electronics14234764`), `ScEnsemble` (*BMC Bioinf.*, Jun 2026), and `SPEC` (*J. Appl. Stat.*, Aug 2026) compute weights from label co-occurrence or internal metrics without coupling `R_m` and perturbation-evaluated feature weights `W`.
- **G4 (Partially Addressed):** `GMM-3WD-CE` (*Sci. Rep.*, Apr 2026) applies clean-pass Otsu thresholding and Otoo-Arthur & van Zyl (`arXiv:2610.17494`, Oct 2026) fix `0.50` support (`Q4`, `Q5`). Fixed `0.80` Core cutoff left `0.10`–`0.24` Core in `diag3` and `0.011` (`1.1%`) on `synth_sparse_highdim`.
- **G5 (Partially Addressed):** `MoDaH` (`arXiv:2512.09259`), `scHelix` (KDD 2026), `scMEDAL` (*Nat. Commun.*, Jun 2026, `10.1038/s41467-026-72666-4`), and `CrossICC` (*Brief. Bioinf.*, 2019, `10.1093/bib/bbz116`) target scRNA-seq or cross-platform cohort setups (`Q2`). On `synth_batch_shift` (`diag2`), tested methods captured batch (`ARI_batch = 0.741–0.785`, `NACC_V6_hybrid = 0.163 ± 0.012`).
- **G6 (Partially Addressed):** `DipDECK` (Leiber et al., KDD 2021, `10.1145/3447548.3467316`), `GAUFS` (Sánchez-López et al., *KBS*, Jul 2026, `10.1016/j.knosys.2026.116436`), `ClusterSwarm` (Ezenkwu et al., Aug 2025, `10.1007/s00607-025-01534-8`), and Tiffeau-Mayer (`arXiv:2607.20799`, Jul 2026) study dip-merging, clean-data UFS, or Pareto external validation (`Q3`, `Q6`, `Q10`). On `synth_sparse_highdim` (`diag1`), `(q90 - q10) / mad` plus scalarized `F(W)` reached only `0.30` recall (`ARI = 0.097 ± 0.123`).
- **G7 (Genuinely Unresolved as Searched):** Monti et al. (2003), `M3C` (2020), and `SPEC` (2026) report global `K` or item weights (`Q8`). None constructs 5-axis per-cluster fingerprints with empirical confidence intervals (`lung` spread `0.5791`, `leukemia` `0.3520`).
- **G8 (Partially Addressed):** Consensus filtering exists (`Q5`), yet Core/Halo downstream integration remains unstandardized; CV accuracy sat near ceiling (`KNN 0.8639–0.8695`).
- **G9 (Partially Addressed):** Search `Q9` noted adaptive PSO operators (Abbal et al., *Modelling*, Jan 2025, `10.3390/modelling6010009`); Phase 5 exposed severe `outliers` collapse (`0.1128` AUC vs `0.2112` for our re-implementation of `Lit_GMM3WD_2026`) and `mean_stability` rising (`0.7476 → 0.8781`) as ARI dropped (`0.4418 → -0.0042`).

---

### A.3. Ranking and Shortlist Selection

Using `gaps/ranking.md`, each gap was scored (`1–10`) across four weighted criteria (`Novelty` `0.35`, `Feasibility` `0.25`, `Tractability` `0.15`, `Contribution` `0.25`): `Score = 0.35·N + 0.25·F + 0.15·T + 0.25·C`.

| Rank | Gap | Status | N / F / T / C | Weighted Score | Decision |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | **G6** | Partially Addressed | 8.5 / 9.5 / 8.5 / 9.5 | **9.00** | **Shortlisted (#1)** |
| **2** | **G5** | Partially Addressed | 9.0 / 8.5 / 8.0 / 9.5 | **8.85** | **Shortlisted (#2)** |
| **3** | **G4 (+G9)** | Partially Addressed | 8.0 / 9.0 / 8.5 / 9.5 | **8.70** | **Shortlisted (#3)** |
| **4** | **G7** | Genuinely Unresolved | 9.5 / 9.0 / 9.0 / 7.0 | **8.68** | **Shortlisted (#4)** |
| **5** | **G9** *(solo)* | Partially Addressed | 7.5 / 9.0 / 8.5 / 9.0 | **8.40** | Merged into #3 |
| **6** | **G3** | Partially Addressed | 7.5 / 7.5 / 7.0 / 6.5 | **7.18** | Not shortlisted |
| **7** | **G8** | Partially Addressed | 6.5 / 9.0 / 8.5 / 4.5 | **6.93** | Not shortlisted |
| **8** | **G2** | Already Addressed | 2.0 / 7.0 / 6.0 / 5.0 | **4.60** | Excluded |
| **9** | **G1** | Already Addressed | 2.0 / 6.5 / 6.0 / 5.5 | **4.60** | Excluded |

Top-scoring gaps `G6`, `G5`, `G4` (jointly resolving `G9` outlier isolation), and `G7` directly targeted Phase 5–6 deficits (`synth_sparse_highdim`, `synth_batch_shift`, `outliers` collapse + Core scarcity, and fingerprint variance). `G3` offered smaller marginal leverage beyond `V4–V6`, `G8` faced saturated downstream CV, and `G1`/`G2` were excluded as already solved.

---

### A.4. Implementation and Validation of Shortlisted Gaps

All extensions implement the label-free `ClusteringMethod` interface (`reports/phase8_report.md`) and were evaluated against `NACC_V6_hybrid` (`6` clean cohorts × `5` seeds `[42..46]` = `30` runs; `5` stress cohorts × `3` levels `[0.25, 0.50, 0.75]` × `3` seeds = `45` runs per perturbation; `5` bootstrap audits). Holm-Bonferroni corrections span all `m = 5` endpoints in `results/aggregated/gap_validation_corrected_stats.csv`, with unit of analysis (`n = datasets` or secondary `n = runs`) stated beside every `p`-value. **Synthetic-data wins are mechanism demonstrations, not evidence of broad generalization.**

#### A.4.1 Gap `G7`: Descriptive Bootstrap Reliability Fingerprints (`NACC_G7_BootstrapFP`)
- **Hypothesis:** Paired sample bootstrapping across 5-axis perturbations quantifies per-cluster uncertainty and distinguishes heterogeneous cluster fragility.
- **Design:** After fitting `NACC_V6_hybrid`, standardized `X` is perturbed across 5 axes (`additive_noise`, `feature_dropout`, `sample_resampling`, `distribution_shift`, `batch_effect`) at levels `(0.2, 0.4, 0.6, 0.8)` and Hungarian-aligned to clean clusters. Pre-drawn bootstrap index arrays (`n_bootstrap = 200`) resample intersection/union indicators vectorially without refitting, outputting `[0.025, 0.975]` intervals and disjoint-pair checks.
- **Datasets & Results:** Across `wdbc`, `leukemia`, `srbct`, `synth_hetero_reliability`, and `lung` (`results/aggregated/gap_validation_summary.json`), mean 95% width was `0.1016` (`wdbc 0.0476` [spread `0.0942`, `22.90s`], `synth_hetero_reliability 0.0657` [`0.1199`, `16.40s`], `lung 0.1102` [`0.3738`, `69.03s`], `leukemia 0.1322` [`0.3571`, `20.97s`], `srbct 0.1524` [`0.0736`, `17.66s`]). Disjoint cluster pairs appeared in `4/5` datasets (`wdbc` `[0,1]`; `leukemia` `[0,1]`; `synth_hetero_reliability` `[0,2],[1,2]`; `lung` `[0,3],[1,3],[2,3],[3,4]`), with none on `srbct`.
- **Trade-offs & Caveats:** Runtimes span `16.4s–69.0s`, and intervals are **descriptive** within-sample bounds rather than Monte Carlo calibrated coverage intervals. **Verdict:** **`supported`**.

#### A.4.2 Gap `G6`: Multimodal Priors & Pareto Consensus (`NACC_G6_Pareto`)
- **Hypothesis:** Complementary `DIVI`, winsorized Bimodality Coefficient (`WinsorBC`), and 1D Otsu priors with Pareto consensus recover sparse subspaces missed by baseline NACC.
- **Design:** Three unsupervised priors screen inputs (`p > 300`) by max-normalized fusion and evaluate candidate masks on perturbed `KMeans` views across stability, separation, inverse noise sensitivity, and dimensionality coverage (`0.15` for `p > 80`, `0.45` otherwise). Non-dominated Pareto candidates partition the 24 consensus views uniformly before stability/error fusion.
- **Datasets & Results:** Across `6` clean cohorts (`30` runs), mean ARI rose `0.4443 → 0.5972` (`Δ = +0.1530`, runtime `1.051s` vs `2.118s`), driven by **`synth_sparse_highdim` (`0.0658 → 1.0000`, `Core 0.0322 → 1.0000`, mechanism demonstration)** and `synth_batch_shift` (`0.1596 → 0.4394`). Holm-corrected `p`-values (`m = 5`) are non-significant: `p_raw = 1.0000, p_Holm = 1.0000` (`n = 6` datasets) and `p_raw = 0.2369, p_Holm = 0.4738` (`n = 30` runs).
- **Trade-offs & Failure Cases:** Degraded biomedical cohorts (`wdbc -0.1536`, `leukemia -0.0940`, `srbct -0.0391`) and `synth_hetero_reliability` (`-0.0093`) due to over-sparse Pareto masks. **Verdict:** **`partially_supported`**.

#### A.4.3 Gap `G5`: Unsupervised Rank-1 Batch Deconfounding (`NACC_G5_BatchDeconfound`)
- **Hypothesis:** Rank-1 SVD gated by singular dominance, loading participation, and residual separation gain suppresses global batch shifts cleanly.
- **Design:** Centered SVD deflates PC1 only when PC1/PC2 variance ratio `≥ 2.0`, loading participation `≥ 0.50`, and residual top-`WinsorBC` `KMeans` separation improves (`CH_def ≥ 1.25·CH_raw` and `Sil_def ≥ Sil_raw + 0.03`), then runs `NACC_V6_hybrid`.
- **Datasets & Results:** Clean 6-dataset ARI rose `0.4443 → 0.5843` (`Δ = +0.1401`), triggering `100%` on `synth_batch_shift` (`0.1596 → 1.0000`, mechanism demonstration) and `0%` on the 5 non-batch cohorts (`Δ = 0.0000` each): `p_raw = 1.0000, p_Holm = 1.0000` (`n = 6` datasets) and secondary `p_raw = 0.0394, p_Holm = 0.1574` (`n = 30` runs). Under `batch_effect` stress (`45` runs across `5` cohorts), ARI barely moved (`0.2472 → 0.2541`, `Δ = +0.0069`; `p_raw = 1.0000, p_Holm = 1.0000` for `n = 5` datasets and `n = 45` runs).
- **Trade-offs & Failure Cases:** Invariant under non-rank-1 block `batch_effect` noise (`wdbc`/`leukemia` unchanged, `srbct +0.0360`). **Verdict:** **`partially_supported`**.

#### A.4.4 Gaps `G4 + G9`: Adaptive Core/Halo & Outlier Shielding (`NACC_G4_AdaptiveOutlier`)
- **Hypothesis:** Shielding gross multivariate `k`-NN anomalies from centroid fitting and calibrating Core/Halo quantiles prevents outlier collapse and Core scarcity.
- **Design:** Median `k`-NN distance MAD `z`-scores flag anomalies (`z_i > 3.0`, keeping `≥ 72%` inliers); `NACC_V6_hybrid` fits on inliers, assigns shielded points to nearest weighted centroids with penalized stability, and sets `Core/Halo` cutoffs via `clip(q70 - 0.10·std, 0.58, 0.85)` and `clip(q25 + 0.05·std, 0.35, core_t - 0.10)`.
- **Datasets & Results:** Under `outliers` stress (`5` datasets × `3` levels × `3` seeds = `45` runs), mean ARI jumped `0.0419 → 0.3747` (`Δ = +0.3329` mechanism demonstration; `0.1037 → 0.4381` at `0.25`, `0.0246 → 0.3918` at `0.50`, `-0.0027 → 0.2943` at `0.75`), improving all 5 cohorts (`leukemia -0.0004 → 0.2360`, `srbct -0.0008 → 0.3174`, `synth_hetero_reliability -0.0005 → 0.7246`, `wdbc 0.2118 → 0.5695`, `synth_sparse_highdim -0.0008 → 0.0262`). Dataset-level `p_raw = 0.0625` yields `p_Holm = 0.3125` (`n = 5` datasets), and secondary run-level `p_raw = 3.13e-12` gives `p_Holm = 1.56e-11` (`n = 45` runs). Clean `Core` fraction rose `0.4396 → 0.4963` (`0.0322 → 0.3222` on `synth_sparse_highdim`).
- **Trade-offs & Failure Cases:** Unconditional clean trimming (`35` samples on `wdbc`, `2` on `leukemia`) lowered clean ARI (`0.4443 → 0.4176`, `Δ = -0.0267`; `wdbc -0.0711`, `leukemia -0.0945`; `p_Holm = 1.0000` at `n = 6` datasets, `0.2529` at `n = 30` runs). **Verdict:** **`partially_supported`**.

---

### A.5. Remaining Limitations and Open Problems

None of `G6`, `G5`, or `G4+G9` improves baseline NACC across every clean and stressed cohort simultaneously. Four open problems remain: (1) **regime gating** so `G6` preserves dense biomedical signal, `G4+G9` spares clean skewed tails, and `G5` handles **non-rank-1/multi-factor batch effects**; (2) **unknown `K` estimation**, since all evaluations supplied oracle ground-truth `K`; (3) **`O(n²)` co-association scaling**, uncoupled from anchor approximations (`G2`); and (4) **formal frequentist coverage simulation** for `G7`'s descriptive intervals.

---

### A.6. Summary Table

| Gap & Extension | Headline Result | Corrected `p_Holm` (Unit) | Verdict |
| :--- | :--- | :--- | :--- |
| **G7** (`NACC_G7_BootstrapFP`) | Descriptive 95% intervals (`mean width 0.1016`); `4/5` disjoint pairs | N/A *(descriptive CIs)* | **`supported`** |
| **G6** (`NACC_G6_Pareto`) | Clean `ΔARI = +0.1530`; sparse demo `0.0658 → 1.0000` | `1.0000` (`n=6` ds); `0.4738` (`n=30` runs) | **`partially_supported`** |
| **G5** (`NACC_G5_BatchDeconfound`) | Clean `ΔARI = +0.1401`; batch demo `0.1596 → 1.0000` | Clean: `1.0000` (`n=6`), `0.1574` (`n=30`); Stress: `1.0000` (`n=5, 45`) | **`partially_supported`** |
| **G4+G9** (`NACC_G4_AdaptiveOutlier`) | Outliers stress `ΔARI = +0.3329` (`0.0419 → 0.3747`) | Stress: `0.3125` (`n=5` ds), `1.56e-11` (`n=45` runs); Clean: `1.0000` (`n=6`) | **`partially_supported`** |

**Target Failures & Main Limitations by Gap:**
- **G7 (`NACC_G7_BootstrapFP`):** Addresses point reliability fingerprints (`lung` spread `0.5791`); limited to descriptive within-sample CIs (no coverage simulation) at `16.4s–69.0s` runtime.
- **G6 (`NACC_G6_Pareto`):** Addresses high-D sparse dropout (`synth_sparse_highdim` ARI `0.097`, recall `0.30`); hurts dense biomedical cohorts (`wdbc -0.1536`, `leukemia -0.0940`, `srbct -0.0391`).
- **G5 (`NACC_G5_BatchDeconfound`):** Addresses technical batch capture (`synth_batch_shift` ARI `0.163`) with `0%` clean false triggers; ineffective on block `batch_effect` perturbations (`ΔARI = +0.0069`).
- **G4+G9 (`NACC_G4_AdaptiveOutlier`):** Addresses `outliers` collapse (`0.1128` AUC) and Core scarcity (`1.1%` sparse); unconditional clean tail trimming lowers clean ARI (`Δ = -0.0267`; `wdbc -0.0711`).


---

## Appendix B: Part A — Held-Out Strengthening, Combined Statistics & Component Ablation (`n = 23`)

To test whether the development (`n = 8`) conclusions of Master Prompt 1 held out of sample, all 23 frozen original methods (`configs/benchmark.yaml`, seeds `[42..51]`) were executed under a pre-specified selection rule (`reports_v2/prereg.md` §1.2) across **15 held-out datasets** (`10` OpenML high-dimensional omics, `2` clinical cohorts, `3` new noisy synthetic regimes = `3,450` held-out benchmark runs plus `3,456` perturbation-curve runs and `6` 5-axis fingerprints, combined `n = 23` / `5,290` runs; full report in `reports_v2/part_a_statistical_strengthening.md`).

### B.1. Omnibus & Pairwise Generalization (`n = 8` Dev vs `n = 15` Held-Out vs `n = 23` Combined)

| Cohort Split | `n` Datasets | Friedman ARI `χ²` (`p`) | Friedman NMI `χ²` (`p`) | Nemenyi `CD_0.05` | `NACC_V6_hybrid` Mean ARI (Rank) | Top Method on Split (Mean ARI, Rank) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Development** | `8` | `42.49` (`0.00545`) | `26.60` (`0.2267`) | `12.26` | **`0.3948`** (**`6.38`**, `#1`) | `NACC_V6_ga` (`0.3982`) / `V6_hybrid` (`6.38`) |
| **Held-Out** | `15` | `26.40` (`0.2350`) | `22.10` (`0.4537`) | `8.95` | `0.2014` (`12.30`, `#11`) | **`Spectral`** (**`0.2637`**, **`7.30`**) |
| **Combined** | `23` | `13.93` (`0.9038`) | `20.40` (`0.5583`) | `7.23` | `0.2686` (`10.24`, `#2`) | **`NACC_V6_filter`** (`0.2711` ARI, `0.3315` NMI) / `Spectral` (`9.80`) |

- **Pairwise, Random-Effects & Power Analysis (`n = 23`, `m = 27` within-split / `m = 54` global Holm):** Zero comparisons between `NACC_V6_hybrid` and any of the 14 classical or 2024–2026 baselines survive Holm correction (`p_Holm = 1.000`). Against `Spectral` on combined data, `ΔARI = -0.0006` (`95% CI [-0.064, +0.061]`, `d_z = -0.004`, `RE p = 0.984`, `ICC = 0.82`); on held-out alone, `NACC_V6_hybrid` trailed `Spectral` (`ΔARI = -0.0624`, `95% CI [-0.120, -0.009]`, `RE p = 0.0496`, `p_Holm27 = 1.000`) and finished 4th on held-out perturbation AUC (`Lit_GMM3WD_2026 = 0.1856`, `StdConsensus_EAC = 0.1747`, `Lit_SDGCA_2024 = 0.1716`, `NACC_V6_hybrid = 0.1511`). Given intra-dataset correlation (`ICC = 0.62–0.83`), 80% power at Bonferroni `α/22` requires `n = 110` datasets vs `KMeans` (`d_z = +0.380`), `n = 415` vs `GMM3WD` (`d_z = +0.192`), and `>5,000` vs `Spectral`.

### B.2. Component-Level Ablation Verdict (`n = 23` Combined)

| Step Tested | Dev `ΔARI` (`n=8`) | Held-Out `ΔARI` (`n=15`) | Combined `ΔARI` (`n=23`, W/T/L) | `p_raw` / `p_Holm27` (`n=23`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `V2 vs V1` *(+Noise Base)* | `+0.0071` | `+0.0144` | `+0.0119` (`12/1/10`) | `0.2914` / `1.0000` | Not significant |
| `V3_hybrid vs V2` *(+GA/PSO)* | `+0.1082` | **`-0.0089`** | `+0.0318` (`10/1/12`) | `0.8076` / `1.0000` | **Failed to generalize** |
| `V4_hybrid vs V3_hybrid` *(+`R_m`)* | `-0.0036` | `+0.0012` | `-0.0005` (`8/3/12`) | `0.5755` / `1.0000` | Neutral / slight loss |
| **`V6_hybrid vs V4_hybrid` *(+`w_m, D_H`)*** | `+0.0141` | `+0.0138` | **`+0.0139`** (`20/1/2`) | **`0.000295` / `0.00796`** | **Supported (`p_Holm54 = 0.0159`)** |
| `V6_hybrid vs V5_hybrid` *(+`R_m`)* | `+0.0085` | `-0.0017` | `+0.0018` (`12/1/10`) | `0.5267` / `1.0000` | Neutral |

Because `V6_hybrid` (`0.2686`) offers zero advantage over `V6_ga` (`0.2702`, `p = 0.988`), `V6_pso` (`0.2679`, `p = 0.893`), or `V6_filter` (`0.2711`, `p = 0.758`), any suggestion to prefer **`NACC_V6_filter`** (quantile contrast filter + error-aware/dissimilarity consensus) over `V6_hybrid` is **strictly exploratory** because `NACC_V6_filter` was identified post-hoc after inspecting the held-out results. Overall Conclusion Point 1 verdict: **`not_supported`** (general superiority / GA+PSO), **`partially_supported`** (for `w_m + D_H` over `V4`).

---

## Appendix C: Part B — Regime Selector (`NACC_Auto`) & Held-Out Extension Re-Validation

To address Open Gap 1 without data leakage, `NACC_Auto` (`src/extensions_v2/auto_nacc.py`, `SHA-256 5f64ea73f2d9f579`) was tuned exclusively on the 8 dev cohorts (`0%` false triggers on all 6 dense dev cohorts; `100%` detection on dev outliers and batch/sparse cohorts) and frozen in `reports_v2/prereg.md` §5 prior to held-out runs (`reports_v2/part_b_extensions_revalidation.md`, `reports_v2/improvements_ledger_v2.csv`).

| Regime & Cohort (`n` ds / `n` runs) | `NACC_V6_hybrid` | `NACC_Auto` | Best Extension Unconditional | `p_raw_ds` / `p_Holm8_ds` (Sec. `p_Holm_run`) | Trigger Summary & Failure Boundary |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Clean Held-Out (`15` / `75`) | `0.1971` | **`0.2737`** (`+0.0767`) | `G4 = 0.3009` / `G6 = 0.2808` | `0.144` / `0.701` (**`0.0087`**) | Left `10/15` cohorts `V6_default` (`0%` loss); caught `tnoise` (`0.034->1.000`), `prostate` (`0.025->0.205`); `33.3%` trigger rate |
| Outliers Held-Out (`6` / `54`) | `0.0013` | **`0.2156`** (`+0.2143`) | `G4 = 0.2166` | `0.0625` / `0.500` (**`5.29e-6`**) | **`100%` hit rate (`0%` miss)**; unseen `0.05–0.35` outliers `0.011 -> 0.351` |
| Batch Stress (`6` / `54`) | `0.1429` | `0.2833` | `G5 = 0.1423` | `0.500` / `1.000` (`0.0258`) | **`85.2%` `G5` miss rate** on non-rank-1 batch; failed `block_3batch` (`-0.001`), `multifactor_4batch` (`0.051`), & real `bladderbatch` (`0.308`) |
| Unseen Sparsity (`n_inf=10..80`) | `0.269` | `0.710` | `G6 = 0.840` | — | Gated `G6` recovers sparse structure while sparing clean dense `mll` (`-0.230` avoided) |
| Held-Out G7 Fingerprints (`6` ds) | — | — | `NACC_G7_BootstrapFP` | — | Disjoint tight vs fragile CIs in `6/6` cohorts (`width 0.068–0.163`) |

**Updated Extension Verdicts:** `G7 = supported` *(as within-sample descriptive CIs)*; `NACC_Auto`, `G4+G9`, `G6`, and `G5` all remain **`partially_supported`**.

---

## Appendix D: Part C — Investigation of Open Gaps (`C1`–`C4`)

All Part C methods were literature-verified (`gaps_v2/verification_log.md`), frozen (`reports_v2/prereg.md` §5), unit-tested (`tests/test_extensions_v2.py`), and jointly Holm-corrected across all `m = 26` comparative hypotheses (`reports_v2/part_c_open_gaps.md`, `gaps_v2/ranking_v2.md`):

1. **C1 — Multi-Factor, Block & Nonlinear Batch Deconfounding (`NACC_C1_MultiBatch`):** Literature (`Q11`) classified `Partially Addressed`. Sequential dense-mode SVD subspace deflation + shrunk pseudo-batch harmonization recovered true clusters on held-out `synth_block_batch` (`0.0008 -> 1.0000` ARI vs `G5 0.0008`, `2.0` factors deflated) and `synth_multifactor_batch` (`0.0512 -> 0.9975`, `2.0` factors), matched `G5` on `synth_nonlinear_batch` (`0.8558`), and triggered on `0/7` dev clean cohorts and `1/15` (`6.7%`) held-out clean cohorts (`+0.018` on `breast_vantveer`). However, it did **not** trigger on real `bladderbatch` (`0.3083`, `p = 1.0`), leaving real multi-batch confounding **Partially Supported (`partially_supported`)**.
2. **C2 — Label-Free `K` Estimation (`NACC_EstK`):** Literature (`Q12`) classified `Already Addressed (general) / Partially Addressed (NACC)`. Across `n = 23` datasets, exact `K` recovery was `k_silhouette = 47.8%`, `k_eigengap = 43.5%`, `k_gap = 26.1%`, `k_nacc = 26.1%` (`33.3%` held-out), and `k_pac = 17.4%`. Replacing oracle `K` with `k_nacc` on the 15 held-out cohorts (`75` runs/mode) preserved partition quality without loss (`NACC_V6_hybrid` ARI `0.2114 -> 0.2203`, NMI `0.2798 -> 0.2948` [highest NMI], `p_raw = 0.575`), whereas `Spectral` fell `-0.0225` ARI (`0.2637 -> 0.2412`). Verdict: **`partially_supported`**.
3. **C3 — Scaling `O(n^2)` Consensus (`NACC_Scalable` Integration):** Literature (`Q13`) classified `Already Addressed` (`G2`, `U-SPEC`/`YACHT`). Integrating `n × n_a` anchor blocks with `w_m, R_m`, and `TruncatedSVD` reduced `n = 2,500` peak memory `19.4x` (`2,909.3 MB -> 149.9 MB`) and runtime `3.7x` (`10.03s -> 2.73s`), scaling linearly to `n = 20,000` in `14.18s` / `1,514.8 MB` (`ARI = 1.000`) while matching `Exact` across 6 real/synthetic datasets (`0.3807` vs `0.3900` ARI, `Δ = -0.0093`, `p_ds = 0.8125`). Verdict: **`supported`** *(engineering integration only; zero algorithmic novelty claimed)*.
4. **C4 — Monte Carlo Frequentist Coverage Study for `G7` (`NACC_C4_BCaFP`):** Across `1,620` simulated intervals (`3 × 3` grid: `n in {60, 120, 240}`, `sigma in {0.5, 0.8, 1.2}`, `60` reps × `3` clusters), `G7_FixedFit_Percentile` severely under-covered population retention (**`62.8%`** overall, dropping to `20.0%` at `n = 60, sigma = 0.5`) because holding fitted partitions fixed ignores estimation variance. `Refit_BCa` (`76.7%`) suffered alignment overshoot at `B = 80`, whereas **`Refit_Percentile` achieved nominal `95.6%` overall coverage** (`+32.8 pp` vs `G7`, `p_raw = 0.0039` across `n = 9` cells, `p_Holm26 = 0.102`). Verdict: **`not_supported`** *(for G7 nominal population coverage)* / **`supported`** *(for coverage audit & `Refit_Percentile` fix)*.

---

## Revised Final Conclusion (Master Prompt 2 Synthesis)

1. **Conclusion Point 1 Revised (`not_supported` overall; `partially_supported` for `w_m + D_H`):** Expanding from `n = 8` dev cohorts to `n = 15` preregistered held-out cohorts (`n = 23` combined) showed that NACC's ranking advantage on the `8` development datasets did **not** generalize to held-out data (`Friedman p = 0.2350` held-out; `p = 0.9038` combined). Under oracle `K` on held-out cohorts, `Spectral` (`0.2637` ARI) and `NACC_V6_filter` (`0.2313`) outperformed `NACC_V6_hybrid` (`0.2014`), and GA/PSO feature optimization (`V3`) overfit low-SNR binary omics (`-0.0089` held-out ARI). **Only the `V6`-vs-`V4` error-aware + dissimilarity weighted-consensus step (`w_m + D_H`) survived Holm correction** (`+0.0139`, `p_Holm27 = 0.0080`). Choosing **`NACC_V6_filter`** (`0.2711` combined ARI) over `V6_hybrid` is an **exploratory recommendation** made post-hoc after inspecting held-out results and still requires prospective confirmation against strong baselines such as `Spectral`.
2. **Conclusion Point 4 Revised (`G7` qualified; `NACC_Auto`, `G4`, `G5`, `G6` `partially_supported`):** Label-free gating (`NACC_Auto`) eliminates `G6`'s clean dense failures (`0%` regression on `10/15` cohorts) while preserving `100%` outlier recovery (`+0.2143`), yet rank-1 batch gating misses `85.2%` of structured batch regimes. Multi-factor SVD deflation (`C1`) fixes unseen synthetic block and multi-factor batches (`1.000` / `0.998` ARI) but still misses real `bladderbatch` (`0.308`). Furthermore, `G7`'s `O(B)` fixed-fit bootstrap is valid **only as a descriptive within-sample CI** (`62.8%` population coverage), whereas `Refit_Percentile` (`95.6%`) is required for calibrated frequentist coverage.
3. **Final Open-Gaps Status:** `C3` (`O(n)` scaling) is closed for engineering (`n = 20,000` in `14.2s`); `G7` calibration (`C4`) is characterized and solved by `Refit_Percentile` at `O(B)` compute cost. Three core scientific problems remain genuinely open: (i) removing subtle multi-batch confounding correlated with tumor subtypes in real cohorts (`bladderbatch`), (ii) replacing noisy `KMeans`-wrapper fitness in GA/PSO with perturbation-robust non-parametric objectives for low-SNR high-dimensional omics, and (iii) reliable unsupervised `K` estimation (`k_nacc = 26.1%`, `k_silhouette = 47.8%`) alongside fast low-cost calibrated CIs.
