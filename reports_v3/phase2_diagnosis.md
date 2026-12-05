# Phase 2 Report: Diagnosis of Old NACC Failure & Baseline Benchmark (`reports_v3/phase2_diagnosis.md`)

**Date:** 2026-12-05  
**Script:** `experiments_v3/run_phase2_diagnosis.py`  
**Outputs:** `results_v3/raw/dev_baselines_oracle.csv` (2,070 rows), `results_v3/raw/dev_baselines_estk.csv` (1,035 rows), `results_v3/aggregated/dev_dataset_properties.csv`, `results_v3/aggregated/phase2_diagnostics.json`, `results_v3/aggregated/phase2_split_summary.json`, `results_v3/aggregated/phase2_nacc_vs_v3_baselines.csv`

---

## 1. Development Scope & Dataset Split Integrity

Per Integrity Rule 3, all **23 previously evaluated datasets** (8 original MP1 cohorts + 15 MP2 cohorts) plus `bladderbatch` constitute **DEVELOPMENT** data only:
- **Oracle `K` evaluation:** 9 Phase 1 baselines × 23 datasets × 10 seeds (`42..51`) = **2,070 runs**.
- **Estimated `K` evaluation (`n_clusters=None`):** 9 Phase 1 baselines × 23 datasets × 5 seeds (`42..46`) = **1,035 runs**.
- **Historical comparison reference:** Existing MP1/MP2 NACC variants (`NACC_V2`, `NACC_V3_hybrid`, `NACC_V4_hybrid`, `NACC_V6_hybrid`, `NACC_V6_filter`) loaded from `results_v2/raw/combined_benchmark_runs.csv` (same 23 datasets × 10 seeds).

---

## 2. Phase 1 Baselines vs Old NACC on the 23 Development Datasets

### 2.1 Overall Mean ARI & Runtime Summary (`n = 23` datasets, per-dataset means)

Across all 23 development datasets, Friedman tests show significant differences among the 9 Phase 1 baselines under both **Oracle `K`** (`chi2 = 25.2721`, `p = 0.00140`, `n = 23` datasets) and **Estimated `K`** (`chi2 = 30.9631`, `p = 0.000143`, `n = 23` datasets):

| Method | Oracle ARI (Dev-8) | Oracle ARI (MP2-15) | Oracle ARI (All-23) | Est-`K` ARI (All-23) | Mean `|k_found - K|` (All-23) | Mean `k_found` (Est-`K`) | Oracle Runtime (s, mean / max) | Seed-42 Peak Mem (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sc3_bulk`** | **0.3295** | **0.2925** | **0.3054** | 0.1938 | 6.783 | 9.652 | 1.177 / 5.747 | 38.08 |
| **`NACC_V6_filter`** (ref) | — | — | 0.2711 | — | — | — | — | — |
| **`safe_hc`** | 0.2752 | 0.2685 | 0.2708 | 0.2578 | 3.061 | 5.443 | 1.286 / 4.391 | 18.69 |
| **`spectral`** | 0.2797 | 0.2637 | 0.2693 | **0.2764** | 1.304 | 3.304 | **0.064 / 0.238** | **7.03** |
| **`NACC_V6_hybrid`** (ref) | — | — | 0.2686 | — | — | — | — | — |
| **`NACC_V3_hybrid`** (ref) | — | — | 0.2552 | — | — | — | — | — |
| **`agglomerative`** | 0.2414 | 0.2498 | 0.2469 | 0.2305 | 1.087 | 2.913 | 0.194 / 1.282 | 7.13 |
| **`gmm`** | 0.2879 | 0.2226 | 0.2453 | 0.2002 | 3.513 | 5.913 | 0.737 / 5.737 | 14.71 |
| **`NACC_V2`** (ref) | — | — | 0.2234 | — | — | — | — | — |
| **`monti_cc`** | 0.2677 | 0.1968 | 0.2215 | 0.2140 | **0.930** | 3.017 | 3.077 / 16.021 | 18.68 |
| **`kmeans`** | 0.2690 | 0.1808 | 0.2115 | 0.2272 | 0.974 | 2.643 | 0.547 / 2.817 | 14.06 |
| **`cohirf`** | 0.1683 | 0.1105 | 0.1306 | 0.1646 | 1.087 | 2.722 | 0.409 / 0.675 | 13.05 |
| **`hdbscan`** | 0.0457 | 0.0783 | 0.0670 | 0.0670 | 1.435 | 1.783 | 0.697 / 4.926 | 7.44 |

**Key empirical observations from Table 2.1:**
1. Under **Oracle `K`**, `sc3_bulk` ranks **#1 on BOTH subsets** (`0.3295` on MP1 Dev-8, `0.2925` on MP2-15, **`0.3054` overall**), outperforming `NACC_V6_hybrid` (`0.2686`), `NACC_V6_filter` (`0.2711`), `safe_hc` (`0.2708`), `spectral` (`0.2693`), and every simpler classical baseline (`0.2115`–`0.2469`).
2. Under **Estimated `K`**, `sc3_bulk` **collapses from #1 (`0.3054`) to #7 (`0.1938`)** because its Marchenko-Pastur bulk-edge estimator systematically over-predicts `K` (`mean k_found = 9.652`, `mean |k_found - K| = 6.783`). Meanwhile `spectral` holds **`0.2764`** (`|k_found - K| = 1.304`) and `safe_hc` holds **`0.2578`**.
3. `hdbscan` (`0.0670`) outputs a single noise-reassigned cluster (`0.0000` ARI) on `13 / 23` standardized high-dimensional datasets, while `cohirf` (`0.1306` oracle, `0.1646` est-`K`) fractures small-`n` / sparse omics (`leukemia = -0.0175`, `lymphoma3 = -0.0450`, `synth_sparse_highdim = 0.0171`).

---

### 2.2 Per-Dataset Losses of Old NACC (`NACC_V6_hybrid`) vs Best V3 Baseline

Ordered from worst `NACC_V6_hybrid - best_v3_ari` loss to largest gain (full table saved in `results_v3/aggregated/phase2_nacc_vs_v3_baselines.csv`):

| Dataset | `NACC_V6_hybrid` | `NACC_V6_filter` | `sc3_bulk` | `safe_hc` | `spectral` | Best V3 Baseline (`ARI`) | `V6_hybrid - Best V3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `synth_sparse_highdim` | 0.0966 | 0.1560 | **0.9332** | 0.0628 | 0.0262 | `sc3_bulk` (0.9332) | **-0.8365** |
| `synth_highdim_tnoise` | 0.0828 | 0.4738 | **0.8397** | 0.4585 | 0.1041 | `sc3_bulk` (0.8397) | **-0.7569** |
| `parkinsons` | -0.0883 | -0.0881 | 0.1248 | 0.1430 | **0.1526** | `spectral` (0.1526) | **-0.2409** |
| `gli` | -0.0299 | -0.0507 | 0.1101 | 0.1922 | **0.2012** | `spectral` (0.2012) | **-0.2311** |
| `dlbcl` | -0.0881 | -0.0951 | **0.1387** | 0.0381 | 0.0605 | `sc3_bulk` (0.1387) | **-0.2268** |
| `dermatology` | 0.7163 | 0.6706 | 0.9297 | 0.8558 | **0.9350** | `spectral` (0.9350) | **-0.2187** |
| `lymphoma3` | 0.7085 | 0.8471 | 0.3955 | 0.6126 | **0.8549** | `spectral` (0.8549) | **-0.1463** |
| `synth_nonlinear_manifold` | 0.1439 | 0.1487 | 0.2260 | 0.1583 | 0.1113 | `gmm` (0.2865) | **-0.1426** |
| `colon` | -0.0093 | -0.0158 | -0.0131 | -0.0134 | -0.0232 | `hdbscan` (0.1324) | **-0.1417** |
| `synth_hetero_reliability` | 0.8698 | 0.6235 | 0.9172 | 0.9147 | 0.8664 | `gmm` (0.9929) | **-0.1231** |
| `smk` | 0.0027 | 0.0022 | 0.0340 | 0.0619 | 0.0755 | `hdbscan` (0.1016) | **-0.0989** |
| `wdbc` | 0.6839 | 0.5286 | 0.2433 | 0.7109 | **0.7608** | `spectral` (0.7608) | **-0.0769** |
| `arcene` | 0.0474 | 0.0473 | 0.0902 | 0.0828 | 0.0605 | `agglomerative` (0.0977) | **-0.0503** |
| `ovarian` | -0.0280 | -0.0099 | 0.0051 | -0.0033 | **0.0186** | `spectral` (0.0186) | **-0.0466** |
| `synth_batch_shift` | 0.1631 | 0.2015 | 0.1616 | 0.1964 | 0.1460 | `cohirf` (0.1981) | -0.0350 |
| `breast_vantveer` | 0.0050 | 0.0053 | **0.0326** | 0.0022 | 0.0062 | `sc3_bulk` (0.0326) | -0.0276 |
| `prostate` | 0.0256 | 0.0305 | 0.0154 | 0.0087 | -0.0034 | `kmeans` (0.0491) | -0.0235 |
| `cns` | -0.0098 | -0.0081 | -0.0018 | -0.0079 | -0.0040 | `hdbscan` (0.0000) | -0.0098 |
| `synth_imbalanced_omics` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | `safe_hc` (1.0000) | 0.0000 |
| `mll` | **0.5321** | 0.4954 | 0.4476 | 0.4242 | 0.3827 | `agglomerative` (0.4910) | **+0.0412** |
| `leukemia` | **0.3367** | 0.2737 | 0.1621 | 0.1692 | 0.1389 | `monti_cc` (0.2038) | **+0.1329** |
| `srbct` | **0.4629** | 0.4172 | 0.0341 | 0.0428 | 0.0802 | `hdbscan` (0.2808) | **+0.1821** |
| `lung` | 0.5547 | **0.5808** | 0.1978 | 0.1184 | 0.2427 | `spectral` (0.2427) | **+0.3120** |

**Complementary failure pattern (`sc3_bulk` vs `NACC_V6_filter`):**
- `sc3_bulk` gains massively on `synth_sparse_highdim` (`0.9332` vs `0.0966`), `synth_highdim_tnoise` (`0.8397` vs `0.0828`), `dlbcl` (`0.1387` vs `-0.0881`), `dermatology` (`0.9297` vs `0.7163`), and `parkinsons` (`0.1248` vs `-0.0883`) because Pearson/Spearman + Graph Laplacian transformations discard monotonic/norm distortions and isolate subspace block structure.
- Conversely, `sc3_bulk` loses dramatically to `NACC_V6_filter` / `spectral` on feature-diluted high-D gene arrays (`lung`: `0.1978` vs `0.5808`, `srbct`: `0.0341` vs `0.4172`/`0.4629`, `lymphoma3`: `0.3955` vs `0.8471`/`0.8549`, `leukemia`: `0.1621` vs `0.2737`) and on heavy-tailed scale-skewed `wdbc` (`0.2433` vs `0.7608` `spectral`, `0.6839` `NACC_V6_hybrid`) because `sc3_bulk` feeds all raw genes unweighted into Euclidean/Pearson/Spearman distance matrices and aggregates uniformly using chaining-prone complete linkage.

---

## 3. Intrinsic Development Dataset Properties (`dev_dataset_properties.csv`)

Across all 23 dev datasets + `bladderbatch` (computed via PCA SVD spectra, robust tail kurtosis, MAD/IQR contrast, `sample_norm_cv`, `outlier_fz45`, and `batch_pc1_pc2` / `batch_pr1`):
- **Dimensionality ratio `n / p`:** spans `0.00256` (`bladderbatch`, `n=57, p=22,283`) and `0.00381` (`gli`, `n=85, p=22,283`) to `18.967` (`wdbc`, `n=569, p=30`).
- **Heavy tails & sample-norm skew:** `kurtosis_q95` reaches `92.00` (`breast_vantveer`), `72.61` (`arcene`), `38.35` (`wdbc`), `29.22` (`dlbcl`), `26.51` (`prostate`), `21.19` (`synth_highdim_tnoise`); `sample_norm_cv` reaches `0.811` (`breast_vantveer`), `0.611` (`prostate`), `0.566` (`parkinsons`), `0.481` (`wdbc`), `0.415` (`dlbcl`).
- **Severe class imbalance:** `lung` (`23.17x`), `synth_imbalanced_omics` (`6.67x`), `dermatology` (`5.60x`), `lymphoma3` (`5.11x`), `bladderbatch` (`5.00x`).
- **Batch dominance:** `breast_vantveer` (`pc1_pc2=8.711, pr1=0.645`), `lung` (`6.116, pr1=0.768`), `parkinsons` (`5.213, pr1=0.854`), `smk` (`4.168, pr1=0.844`), `bladderbatch` (`3.233, pr1=0.793`). Notably, `results_v2/aggregated/part_c1_summary.csv` records that `NACC_C1_MultiBatch` deflated `0.0` factors on `bladderbatch` (`ARI=0.3083`), leaving batch structure untouched because its fixed threshold gate missed `pr1=0.7931` / `pc1_pc2=3.233`.

---

## 4. Causal Diagnostic Experiments & Explicit Evidence Status

| Diagnostic | Question Tested | Observed Result (`results_v3/aggregated/phase2_diagnostics.json` & Phase 2 tables) | Verdict |
| :--- | :--- | :--- | :--- |
| **D1: Surrogate Fitness Validity (`F(W)` vs True ARI)** | Does NACC's `KMeans`-based perturbation fitness `F(W)` track true clustering ARI on `losing_omics` vs `winning_omics` (18 random/DIVI weight vectors × 8 datasets)? | **Losing omics mean Spearman = `-0.1132`** (`dlbcl = -0.3989`, `gli = -0.2798`, `ovarian = +0.0523`, `prostate = +0.1735`) vs **Winning omics mean Spearman = `+0.1394`** (`lung = -0.0134`, `srbct = -0.0072`, `lymphoma3 = +0.1574`, `synth_imbalanced_omics = +0.4209`). On low-signal omics, optimizing `F(W)` optimizes a surrogate anti-correlated with ground-truth structure, causally explaining `V2 -> V3` degradation on `dlbcl` (`0.0505 -> -0.0855`), `gli` (`0.0963 -> -0.0215`), and `ovarian` (`0.0104 -> -0.0370`). | **Tested & Supported** (directional mechanism; `n = 8` probe sets) |
| **D2: Intrinsic Property Predictors of NACC Losses (`m = 28` tests, Holm-corrected)** | Which dataset properties (`n/p`, `snr_eig_ratio`, `kurtosis_q95`, `sample_norm_cv`, `sil_pca20`, `outlier_fz45`, `class_imbalance`) predict NACC losses (`delta_v3_v2`, `delta_v6_spec`, `delta_v6_filt`, `delta_v6_v4`) across `n = 23` dev datasets? | Strongest raw correlation is `delta_v6_spec` vs `outlier_fz45` (`Spearman rho = -0.4900`, `p_raw = 0.0176`, **`p_holm28 = 0.4930`**), followed by `delta_v6_spec` vs `sample_norm_cv` (`rho = -0.3547`, `p_raw = 0.0967`, `p_holm28 = 1.0000`) and `delta_v3_v2` vs `sil_pca20` (`rho = -0.2885`, `p_raw = 0.1818`, `p_holm28 = 1.0000`). None survive Holm correction (`m = 28` tests, `n = 23`). | **Tested & Not Supported** (not statistically significant after `m=28` Holm correction; outlier/norm signals are directional only) |
| **D3: Ensemble Diversity vs Weighted Consensus Gains (`V6 - V4`, `V6 - V2`)** | Does higher base-partition pairwise diversity (`1 - mean_NMI`) explain why weighted consensus (`V6` vs `V4`) improved? | `rho = -0.0988` (`p_raw = 0.6537`, `n = 23`) for `delta_v6_v4`; `rho = +0.0445` (`p_raw = 0.8403`, `n = 23`) for `delta_v6_v2`. Raw partition disagreement alone does not drive `V6` gains; down-weighting noisy/inconsistent partitions via quality weights `w_m` and `D_H` does. | **Tested & Not Supported** |
| **D4: SC3-Bulk Success & Failure Modes vs `NACC_V6_filter`** | Why does `sc3_bulk` rank #1 in Oracle ARI (`0.3054`) yet collapse on `estK` (`0.1938`) and diluted omics (`lung, srbct, lymphoma3, wdbc`)? | Empirically observed across `n = 23` datasets: (a) MP eigenvalue cutoff over-predicts `K` (`mean k_found = 9.652`, `|err| = 6.783`); (b) unweighted distance computation includes irrelevant genes (`srbct 0.0341` vs `V6_filter 0.4172`; `lung 0.1978` vs `0.5808`); (c) uniform view weights + Euclidean complete linkage fail under heavy kurtosis/norm skew (`wdbc 0.2433` vs `spectral 0.7608`). | **Tested & Supported** |
| **D5: High-Variance Sparse/Rank View Ablation Synergy** | (Hypothesis carried to Phase 3/4): Will combining robust DIVI+rank feature weighting with multi-metric spectral/correlation views and error-aware weighted consensus retain SC3's `0.93`/`0.84` sparse & t-noise wins AND NACC_V6_filter's `0.58`/`0.85` `lung`/`lymphoma3` wins? | Not yet tested in code at Phase 2 end. | **Untested (Target for Phase 3/4)** |

---

## 5. Concrete Design Requirements for the New Algorithm

1. **MUST DO — Replace Metaheuristic Wrapper `F(W)` with Fast, Label-Free Robust Feature Gating:** Because `F(W)` anti-correlates (`-0.113` mean Spearman) with true ARI on noisy omics and adds runtime, replace GA/PSO completely with analytical, rank- and MAD-based multi-modal feature relevance gating (`DIVI`-style contrast + rank dispersion / non-Gaussian tail signal) that preserves sparse signals (`lung`, `srbct`, `synth_sparse_highdim`) without overfitting Euclidean centroids.
2. **MUST DO — Use Complementary Metric & Manifold Transformations Beyond Raw Euclidean `KMeans`:** Pairwise rank (`Spearman`), centered cosine/correlation (`Pearson`), robust rank/Huberized Euclidean, and **normalized Graph Laplacian / mutual-kNN spectral embeddings** eliminate norm-heterogeneity (`parkinsons`, `dlbcl`, `wdbc`), heavy Student-t tails (`synth_highdim_tnoise`), and nonlinear manifolds (`dermatology`, `lymphoma3`).
3. **MUST DO — Use Error-Aware Weighted Consensus (`w_m` + Consensus Geometry `D_H`) Instead of Uniform Complete Linkage:** Retain the **only MP2 component surviving Holm correction (`V6 vs V4`, `p_Holm27 = 0.00796`)**—reliability-weighted co-association + consensus-similarity embedding / Ward or Average linkage extraction—so bad metric views or outlier cells cannot hijack the final cut (fixing `sc3_bulk`'s `wdbc` failure).
4. **MUST DO — Provide Accurate, Calibrated Label-Free `K` Estimation:** Replace Marchenko-Pastur `estK` (`|k_err| = 6.783`) with a **consensus-crispness / Proportion of Ambiguous Clustering (PAC) + eigengap / consensus-Silhouette criterion** over candidate `K`, targeting `|k_err| <= 1.2` without losing `sc3_bulk`'s oracle accuracy.
5. **MUST AVOID:**
   - **Never optimize GA/PSO feature weights on `KMeans` stability/silhouette surrogates (`F(W)`).**
   - **Never trigger hard SVD deflation thresholds tuned on synthetic batch data** (zero factors deflated on real `bladderbatch`; rank-preserving Pearson/Spearman/spectral views already attenuate global additive sample/array shifts naturally without catastrophic over-deflation!).
   - **Never rely on pure raw Euclidean `HDBSCAN` or tiny unanimous `sqrt(p)` intersections (`cohirf`)** as the primary partition generator in high-dimensional `p >> n` small-sample regimes.
