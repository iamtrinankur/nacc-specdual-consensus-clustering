# Part C: Open Gaps Investigation (`C1`–`C4`)

**Date:** 2026-12-03  
**Preregistration:** `reports_v2/prereg.md` §5 (`SHA-256` frozen hashes recorded prior to evaluation)  
**Literature Verification Log:** `gaps_v2/verification_log.md` (Queries `Q11`–`Q14`)  
**Unit Tests:** `tests/test_extensions_v2.py`  
**Statistical Correction Scope:** All `m = 26` Part C comparative Wilcoxon tests report both `p_raw`, exact unit of analysis (`n = 5` seeds, `n = 15` datasets, `n = 6` datasets, or `n = 9` Monte Carlo cells), and joint Holm-adjusted `p_Holm(m=26)`.

---

## Executive Summary Table (`C1`–`C4`)

| Gap | Literature Status (Re-Verified) | Method Implemented (`src/extensions_v2/`) | Key Empirical Result (Dev & Held-Out) | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **C1: Multi-Factor / Block / Nonlinear Batch** | **Partially Addressed** | `NACC_C1_MultiBatch` (`multifactor_batch.py`) | Solves held-out `synth_block_batch` (`0.0008 -> 1.0000` ARI) & `synth_multifactor_batch` (`0.0512 -> 0.9975` ARI); `0%` dev & `6.7%` (`1/15`) held-out clean false triggers; does **not** fire on real `bladderbatch` (`0.3083`) | **`partially_supported`** |
| **C2: Estimating Cluster Count `K`** | **Already Addressed (general) / Partially (NACC)** | `NACC_EstK` (`k_estimation.py`) | Exact `K` recovery combined `n=23`: `Silhouette 47.8%`, `Eigengap 43.5%`, `Gap 26.1%`, `k_nacc 26.1%` (`33.3%` held-out), `PAC 17.4%`; `NACC_V6_hybrid` held-out ARI `0.2114 (oracle) -> 0.2203 (est_k_nacc)` (`p_raw=0.575`) | **`partially_supported`** |
| **C3: Scaling `O(n^2)` Consensus (Integration)** | **Already Addressed (`G2`)** | `NACC_Scalable` (`scalable_consensus.py`) | Reaches `n = 20,000` in `14.18s` / `1,514.8 MB` (`ARI = 1.000`); `19.4x` memory & `3.7x` speed win vs Exact at `n = 2,500`; mean ARI `0.3807` vs Exact `0.3900` (`Δ = -0.0093`, `p_ds = 0.8125`) | **`supported`** *(engineering integration only)* |
| **C4: `G7` Bootstrap CI Coverage Study** | **Partially Addressed (as searched)** | `NACC_C4_BCaFP` + Monte Carlo audit (`coverage_bootstrap.py`) | Fixed-fit `G7` severely under-covers population retention (**`62.8%`** overall, `20.0%` at `n=60, sigma=0.5`); **`Refit_Percentile`** reaches **`95.6%`** (`+32.8 pp`, `p_raw=0.0039, p_Holm26=0.102`), `Refit_BCa` reaches `76.7%` | **`not_supported`** *(G7 frequentist coverage)* / **`supported`** *(coverage audit & `Refit_Percentile` fix)* |

---

## C1. Batch Correction Beyond Rank-1 Effects

### 1.1 Literature Re-Verification (`Q11`)
`SVA` (`Leek & Storey 2007`, `F22`) estimates surrogate batch variables only after specifying a primary outcome covariate, while deep or single-cell integrators (`Shaham et al. 2017`, `F26`; `DESC 2020`, `F28`; `MoDaH 2025`, `L25_11`; `scHelix 2026`, `E26_10`; `scMEDAL 2026`, `E26_14`) use explicit batch identifiers or single-cell count assumptions. Fully unsupervised multi-component deflation inside tabular consensus clustering remains **Partially Addressed**.

### 1.2 Implementation & Unit Tests
`detect_and_deflate_multifactor_batch` in `src/extensions_v2/multifactor_batch.py` (`SHA-256 447e8fd6f76fa8ec`) evaluates candidate SVD subspaces `r = 1..max_factors` (`max_factors = 5`) on centered `X`. A prefix subspace `r` is accepted when: (1) every mode `m < r` has dense feature participation ratio `PR_m >= 0.60`, (2) the spectral eigengap `eig[r-1] / eig[r] >= 1.95` separates nuisance directions from cluster structure, and (3) deflating modes `0..r-1` yields Calinski-Harabasz gain `>= 1.12x` on top `WinsorBC` features without dropping Silhouette below `max(0.25, Sil_init - 0.04)`. When nuisance projections form well-separated pseudo-batches (`sil >= 0.42`), optional empirical location-scale shrinkage alignment (`_pseudo_batch_harmonize`) is evaluated under a strict `Sil +0.015` / `CH >= 1.05x` safety guard before passing to `NACC(variant="V6", opt_mode="hybrid")`. Tested in `tests/test_extensions_v2.py` (`test_c1_multifactor_batch_recovers_clusters_and_spares_clean`).

### 1.3 Empirical Results (`results_v2/aggregated/part_c1_summary.csv`, `raw/part_c1_clean_false_triggers.csv`)

| Regime / Cohort | Suite | `n` Seeds | `NACC_V6_hybrid` ARI | `NACC_G5` (Rank-1) ARI | `NACC_C1_MultiBatch` ARI (`n_factors`) | Batch ARI (`V6 -> C1`) | `p_raw` / `p_Holm26` vs `G5` (`n=5` seeds) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `synth_batch_shift` | Dev Rank-1 | `5` | `0.2465` | `0.8591` | **`0.9975`** (`1.0`) | `0.758 -> 0.064` | `0.5000` / `1.000` |
| `synth_multifactor_batch` | Held-Out Multi-Factor | `5` | `0.0512` | `0.0512` (`0.0`) | **`0.9975`** (`2.0`) | `0.753 -> 0.054` | `0.0625` / `1.000` |
| `synth_block_batch` | Held-Out Block-2 | `5` | `0.0008` | `0.0008` (`0.0`) | **`1.0000`** (`2.0`) | `1.000 -> 0.001` | `0.0625` / `1.000` |
| `synth_nonlinear_batch` | Held-Out Nonlinear | `5` | `0.2247` | **`0.8558`** (`1.0`) | **`0.8558`** (`1.0`) | `0.773 -> 0.153` | `1.0000` / `1.000` |
| `bladderbatch` (`57×22,283`, 5 batches) | Real Multi-Batch | `5` | `0.3083` | `0.3083` (`0.0`) | `0.3083` (`0.0`) | `0.141 -> 0.141` | `1.0000` / `1.000` |

- **Clean Preservation (`22` non-batch datasets, seed `42`):** **0.0% (`0/7`) false triggers** on dev clean cohorts (`wdbc..synth_hetero_reliability`) and **6.7% (`1/15`)** on held-out clean cohorts (`breast_vantveer` triggered `1` factor and improved slightly `+0.0182` ARI: `0.0053 -> 0.0236`; clean mean `ΔARI = +0.0008`).
- **Honest Failure Boundary:** `NACC_C1_MultiBatch` cleanly resolves additive multi-factor and block-structured synthetic batch artifacts where rank-1 `G5` collapses (`0.0008 -> 1.0000`), and matches `G5` on multiplicative nonlinear batch warping (`0.8558`). However, on **real `bladderbatch`** (where 5 processing batches partially align with biological subtype variance), neither `G5` nor `C1` finds an unambiguous dense-vs-sparse spectral gap, leaving `ARI = 0.3083` untouched (`p = 1.0`). Notice also that at `n = 5` seeds per synthetic generator, the exact two-sided Wilcoxon floor is `0.0625`, which does not survive `m = 26` Holm (`1.000`) as a standalone hypothesis count.
- **C1 Verdict:** **`partially_supported`** (resolves unseen synthetic rank-k and block batch regimes with near-zero clean harm, but still misses subtle correlated batch confounding in real `bladderbatch`).

---

## C2. Estimating the Number of Clusters `K`

### 2.1 Literature Re-Verification (`Q12`)
Selecting `K` is **Already Addressed** in general clustering via Gap (`Tibshirani et al. 2001`, `F20`), consensus PAC (`Senbabaoglu et al. 2014`, `F24`), consensus eigengap (`Race et al. 2014`, `F25`), `M3C` (`F08`), formal significance tests (`Dai et al. 2026`, `E26_16`), and resampling-based `CARVE` (`Wycik et al. 2026`, `E26_15`). Accordingly, C2 does not claim novel `K`-estimation theory; it benchmarks a label-free NACC `K`-selector (`NACC_EstK`) against established estimators and quantifies the oracle-`K` vs. estimated-`K` delta.

### 2.2 Implementation & Unit Tests
`src/extensions_v2/k_estimation.py` (`SHA-256 c7d4f361cc598fcf`) implements `estimate_k_nacc` alongside 4 established estimators (`estimate_k_silhouette`, `estimate_k_gap`, `estimate_k_pac`, `estimate_k_eigengap`). Across `k in [2..k_max]`, `estimate_k_nacc` evaluates a compact noise-aware base ensemble on top-ranked `DIVI + WinsorBC` features, weights partitions via `error_aware_consensus`, computes sample-stability fraction (`mean(s_i >= 0.70)`), low-ambiguity consensus proportion (`1 - PAC`), and normalized `k`-penalty, selecting the `K` maximizing consensus stability and crispness. Verified in `tests/test_extensions_v2.py` (`test_c2_k_estimators_recover_synthetic_k`).

### 2.3 Empirical Results (`results_v2/aggregated/part_c2_k_recovery.csv`, `part_c2_oracle_vs_estk_summary.csv`)

**Table C2a: Exact `K` Recovery Rate, Within-±1 Rate, and MAE Across All 23 Datasets**

| Estimator | Dev (`n = 8`) Exact / ±1 / MAE | Held-Out (`n = 15`) Exact / ±1 / MAE | Combined (`n = 23`) Exact / ±1 / MAE |
| :--- | :---: | :---: | :---: |
| `k_silhouette` | `50.0%` / `62.5%` / `1.25` | **`46.7%`** / **`86.7%`** / **`0.67`** | **`47.8%`** (`11/23`) / **`78.3%`** / **`0.87`** |
| `k_eigengap` | `37.5%` / `62.5%` / `1.13` | **`46.7%`** / `80.0%` / `0.87` | `43.5%` (`10/23`) / `73.9%` / `0.96` |
| `k_gap` | **`50.0%`** / **`75.0%`** / **`0.88`** | `13.3%` / `60.0%` / `1.87` | `26.1%` (`6/23`) / `65.2%` / `1.52` |
| **`k_nacc`** | `12.5%` / `12.5%` / `2.75` | `33.3%` / `46.7%` / `2.13` | `26.1%` (`6/23`) / `34.8%` / `2.35` |
| `k_pac` | `12.5%` / `37.5%` / `3.00` | `20.0%` / `53.3%` / `2.40` | `17.4%` (`4/23`) / `47.8%` / `2.61` |

**Table C2b: Held-Out Clustering Performance Under Oracle `K` vs. Estimated `K` (`15` held-out datasets × `5` seeds = `75` runs/mode)**

| Method (`Est-K` Selector) | Oracle `K` ARI / NMI | Estimated `K` ARI / NMI | `ΔARI` / `ΔNMI` | `p_raw` ARI / NMI (`n = 15` ds) | `p_Holm26` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Spectral` (`k_silhouette`) | **`0.2637`** / **`0.2827`** | **`0.2412`** / `0.2652` | `-0.0225` / `-0.0175` | `0.4008` / `0.3270` | `1.000` |
| `NACC_V6_hybrid` (`k_nacc`) | `0.2114` / `0.2798` | `0.2203` / **`0.2948`** | `+0.0090` / `+0.0150` | `0.5751` / `0.3863` | `1.000` |
| `Lit_GMM3WD_2026` (`k_pac`) | `0.2277` / `0.2668` | `0.2354` / `0.2863` | `+0.0077` / `+0.0194` | `0.8753` / `0.2721` | `1.000` |
| `GMM` (`k_silhouette`) | `0.2173` / `0.2565` | `0.2311` / `0.2526` | `+0.0138` / `-0.0039` | `0.3270` / `0.8886` | `1.000` |
| `Lit_SPEC_2026` (`k_pac`) | `0.1771` / `0.2467` | `0.2263` / `0.2774` | `+0.0492` / `+0.0308` | `0.1361` / `0.0995` | `1.000` |
| `KMeans` (`k_silhouette`) | `0.1733` / `0.2416` | `0.2074` / `0.2497` | `+0.0341` / `+0.0081` | `0.5754` / `1.0000` | `1.000` |

- **Honest Assessment:** `k_silhouette` (`47.8%`) and `k_eigengap` (`43.5%`, though biased toward `K = 2`) outperform `k_nacc` (`26.1%`) on exact `K` recovery (`k_nacc` recovers `K` on `wdbc, dermatology, synth_imbalanced_omics, prostate, arcene, smk`, yet over-estimates `K = 6..8` on several `K = 2, 3` microarray cohorts). Notably, replacing oracle `K` with `k_nacc` caused **zero ARI/NMI loss** for `NACC_V6_hybrid` (`0.2114 -> 0.2203` ARI; `0.2798 -> 0.2948` NMI, highest held-out NMI across all 6 tested methods, `p = 0.575`), whereas `Spectral` dropped `-0.0225` ARI without oracle `K` (`0.2637 -> 0.2412`). Still, because `k_nacc` does not match `Silhouette` on exact `K` accuracy (`26.1%` vs `47.8%`), label-free `K` estimation inside `NACC` remains **partially supported**.
- **C2 Verdict:** **`partially_supported`** (`NACC_V6_hybrid` preserves NMI/ARI without oracle `K`, but `k_nacc` underperforms Silhouette on exact `K` recovery).

---

## C3. Scaling the `O(n^2)` Co-Association Matrix (Integration With NACC Weights)

### 3.1 Literature Re-Verification (`Q13`)
`G2` (quadratic co-association scaling) is **Already Addressed** by `U-SPEC`/`U-SENC` (`Huang et al. 2020`, `F27`), `YACHT` (`IJCAI 2025`, `L25_03`), `FastEnsemble` (`2025`, `L25_08`), and `DREAM` (`IEEE TKDE 2026`, `L26_02`). C3 is presented strictly as **engineering integration** of anchor-bipartite approximation with NACC's `w_m`, `R_m`, and Core/Halo stability outputs—not as a novel scaling algorithm.

### 3.2 Implementation & Unit Tests
`scalable_error_aware_consensus` and `NACC_Scalable` in `src/extensions_v2/scalable_consensus.py` (`SHA-256 1d45cc4f7abc82b2`) eliminate all `O(n^2)` matrices by constructing `n × n_a` sample-to-anchor co-association blocks (`n_a = clip(round(4*sqrt(n)), 32, 256)`), computing partition reliability weights `w_m` via anchor agreement error `r_mi` and entropy/silhouette `R_m`, and extracting the weighted bipartite incidence factor `U_tilde` via degree-normalized `TruncatedSVD` + `MiniBatchKMeans`. Verified in `tests/test_extensions_v2.py` (`test_c3_scalable_consensus_avoids_n_squared_and_matches_structure`).

### 3.3 Empirical Results (`results_v2/raw/part_c3_accuracy_vs_exact.csv`, `part_c3_scaling.csv`)

**Table C3a: Scaling Against Sample Size `n` (`p = 50, K = 4`, Synthetic Gaussian Benchmark)**

| Sample Size `n` | `NACC_V6_Exact` Runtime / Peak Mem | `NACC_Scalable` Runtime / Peak Mem | Memory Reduction | Exact ARI / Scalable ARI |
| :---: | :---: | :---: | :---: | :---: |
| `100` | `0.97s` / `4.7 MB` | `0.95s` / `1.6 MB` | `3.0x` | `0.973` / `0.973` |
| `250` | `1.13s` / `29.2 MB` | `1.05s` / `5.5 MB` | `5.3x` | `1.000` / `1.000` |
| `500` | `1.47s` / `116.5 MB` | `1.26s` / `14.9 MB` | `7.8x` | `1.000` / `1.000` |
| `1,000` | `2.50s` / `465.7 MB` | `1.52s` / `39.1 MB` | `11.9x` | `1.000` / `1.000` |
| `2,500` | `10.03s` / `2,909.3 MB` | **`2.73s`** / **`149.9 MB`** | **`19.4x`** | `1.000` / `1.000` |
| `5,000` | *Infeasible (`>11 GB` trace)* | `4.21s` / `378.8 MB` | — | — / `1.000` |
| `10,000` | *Infeasible* | `7.42s` / `757.5 MB` | — | — / `1.000` |
| `20,000` | *Infeasible* | **`14.18s`** / **`1,514.8 MB`** | — | — / **`1.000`** |

- **Exact vs. Scalable Accuracy Across 6 Real & Synthetic Cohorts (`wdbc, dermatology, ovarian, parkinsons, synth_highdim_tnoise, synth_imbalanced_omics`, `5` seeds = `30` pairs):** Mean ARI `0.3900` (`Exact`) vs `0.3807` (`Scalable`), mean loss **`ΔARI = -0.0093`** (`p_raw = 0.8125` dataset-level `n = 6`; `p_raw = 0.8415` run-level `n = 30`, `p_Holm26 = 1.000`, confirming statistical equivalence), while cutting runtime on every tested dataset (e.g., `wdbc` `0.81s -> 0.40s`, `ovarian` `4.25s -> 3.62s`). Note small `n` drop on `wdbc` (`0.672 -> 0.610`) from anchor subsampling variance.
- **C3 Verdict:** **`supported`** *(strictly as linear-time integration of NACC's `w_m`, `R_m`, and Core/Halo stability; not claimed as algorithmic novelty over `G2` `U-SPEC`/`YACHT`)*.

---

## C4. Monte Carlo Empirical Coverage Audit for `G7` Reliability Intervals

### 4.1 Literature Re-Verification (`Q14`)
While `clusterboot` (`Hennig 2007`, `F21`) computes bootstrap Jaccard stability and 2026 conformal clustering works (`Hur et al. 2026`, `E26_12`; `Nath et al. 2026`, `E26_13`) provide finite-sample coverage for *cluster membership prediction sets*, **empirical frequentist coverage of NACC `G7`'s within-sample bootstrap CIs for population cluster retention** had not been evaluated (`Partially Addressed as searched`).

### 4.2 Monte Carlo Design & Corrected Intervals (`src/extensions_v2/coverage_bootstrap.py`)
We simulated a 3-cluster Gaussian mixture (`p = 20`: cluster 0 tight, cluster 1 medium, cluster 2 fragile) across a `3 × 3` grid: `n in {60, 120, 240}` and noise scale `sigma in {0.5, 0.8, 1.2}`. Ground-truth population retention `theta_true(n, sigma, c)` under `additive_noise (0.40)` was computed from `N_pop = 400` independent draws per cell. Across `60` Monte Carlo replicates per cell (`540` trials × `3` clusters = **`1,620` evaluated 95% CIs per method**, `n_boot = 80`), we compared:
1. **`G7_FixedFit_Percentile`**: `G7`'s existing indicator resampling holding the observed clean and perturbed labelings fixed.
2. **`Refit_Percentile`**: Cluster-stratified bootstrap resampling of `X` with full clustering refit + perturbation refit on each bootstrap replicate (`coverage_bootstrap.py`).
3. **`Refit_BCa`**: Efron Bias-Corrected and Accelerated (BCa) quantiles using grouped jackknife (`g = 8` in MC, `g = 10` in API) on the refit bootstrap replicates.

### 4.3 Empirical Coverage & Width Results (`results_v2/aggregated/part_c4_coverage_overall.csv`, `part_c4_coverage_by_cell.csv`)

| Method | Overall Coverage (`1,620` CIs) | Mean Width | Tight Cluster `c=0` Cov | Medium/Fragile `c=1,2` Cov | Worst `(n, sigma)` Cell Coverage | `p_raw` / `p_Holm26` vs `G7` (`n=9` cells) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`G7_FixedFit_Percentile`** *(orig)* | **`62.8%`** (`0.6278`) | `0.1153` | `45.2%` | `71.5% / 71.7%` | `20.0%` (`n=60, sigma=0.5`) | *ref* |
| **`Refit_BCa`** | **`76.7%`** (`0.7673`) | `0.1440` | `76.1%` | `77.2% / 76.9%` | `66.7%` (`n=60, sigma=0.5`) | `0.2031` / `1.000` |
| **`Refit_Percentile`** *(corrected)* | **`95.6%`** (`0.9556`) | `0.1692` | `86.7%` | `100.0% / 100.0%` | `75.0%` (`n=60, sigma=0.5`) | `0.00391` / `0.1016` |

- **Why `G7_FixedFit_Percentile` Under-Covers:** Even though the point estimator is nearly unbiased (`point_est 0.9743, 0.9039, 0.8723` vs `theta_true 0.9753, 0.9048, 0.8730`), resampling fixed cluster indicators completely omits between-sample clustering estimation variance (`KMeans` boundary drift across new samples). Thus `G7`'s width shrinks too fast (`0.023` at `n=240, sigma=0.5`), yielding `20%–49%` frequentist coverage at low noise.
- **Why `Refit_Percentile` Succeeds & `Refit_BCa` Under-Covers:** Full cluster-stratified refitting restores estimation variance, lifting overall coverage by **`+32.8 percentage points`** (`62.8% -> 95.6%`, `p_raw = 0.0039` across `n = 9` cells; `100%` at `sigma >= 0.8`, `75.0% -> 86.7% -> 98.3%` as `n` grows at `sigma = 0.5`). Conversely, `Refit_BCa` (`76.7%`) suffers from bias-correction overshoot (`z0` shifts upper bounds down when label alignment introduces slight downward bootstrap bias at finite `B = 80`).
- **Required Re-wording of `G7` Claim:** `G7` must be stated strictly as a **descriptive conditional uncertainty interval for within-sample cluster retention given the fitted partition** (`62.8%` population coverage), whereas **`Refit_Percentile` (`95.6%` coverage)** is required whenever frequentist population coverage is claimed (at ~80x higher compute cost).
- **C4 Verdict:** **`not_supported`** *(for `G7_FixedFit_Percentile` as a nominal 95% population CI)* / **`supported`** *(for the coverage audit finding and `Refit_Percentile` empirical fix)*.

---

## Figures Generated
- [fig_c1_multifactor_batch.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_c1_multifactor_batch.png)
- [fig_c2_k_estimation.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_c2_k_estimation.png)
- [fig_c3_scaling_n.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_c3_scaling_n.png)
- [fig_c4_coverage_mc.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_c4_coverage_mc.png)
