# Phase 6 Report: Prospective Held-Out Evaluation & Statistical Testing (`reports_v3/phase6_heldout.md`)

**Date:** 2026-12-05  
**Script:** `experiments_v3/run_phase6_heldout.py`  
**Datasets (`19` Brand-New Cohorts):** `data_v3/dataset_cards_v3.md` (`15` OpenML biomedical/molecular + `4` synthetic, disjoint from all 24 MP1/MP2/Dev datasets)  
**Saved Outputs:** `results_v3/raw/heldout_oracle_runs.csv` (2,470 runs), `results_v3/raw/heldout_estk_runs.csv` (2,470 runs), `results_v3/raw/heldout_downstream_cv.csv` (741 method-seed-classifier records), `results_v3/raw/heldout_perturbation_curves.csv` (2,160 runs), `results_v3/aggregated/heldout_statistics.json`, `results_v3/figures/fig1..fig5.png`

---

## 1. Execution & Preregistration Compliance

- All 5 SHA-256 frozen source modules passed `tests/test_prereg_v3_hashes.py` untouched before and after Phase 6 execution.
- All 13 methods (`specdual_ec` + 3 ablations + 9 Phase 1 baselines) received identical preprocessed/standardized `X`, identical seeds (`42..51`), identical Oracle `K` and Estimated `K` (`k_max = min(10, n-1)`), and identical compute resources (`12` single-threaded workers).

---

## 2. Primary Held-Out Benchmark (`n = 19` Datasets × `10` Seeds, Unit = Per-Dataset Mean)

### 2.1 Overall Held-Out Summary: Oracle `K` vs Estimated `K`

Friedman omnibus tests across all 13 methods on `n = 19` held-out datasets are highly significant for both **Oracle `K`** (`chi2 = 45.5122`, `p = 8.417e-06`, Nemenyi `CD = 4.186`) and **Estimated `K`** (`chi2 = 72.9472`, `p = 8.962e-11`, Nemenyi `CD = 4.186`):

| Method | Oracle ARI (Rank) | Oracle NMI | Oracle Purity | Oracle Sil | Est-`K` ARI (Rank) | Est-`K` NMI | Est-`K` Mean `k_found` (`|err|`) | Runtime (s, Orac / Est-`K`) | Seed-42 Peak Mem (MB, Orac / Est-`K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`specdual_uniform`** | **0.5676** (5.68) | **0.5896** | 0.8500 | 0.0861 | **0.5812** (**4.32**) | **0.5995** | 4.063 (1.316) | 3.199 / 5.286 | 106.05 / 110.24 |
| **`specdual_ec`** | 0.5634 (**5.58**) | 0.5835 | **0.8502** | 0.0889 | 0.5695 (4.84) | 0.5893 | 3.874 (1.379) | 3.404 / 7.414 | 106.10 / 110.25 |
| **`safe_hc`** | 0.5549 (5.82) | 0.5697 | 0.8369 | 0.0825 | 0.5335 (4.47) | 0.5492 | 3.847 (1.405) | 3.496 / 21.616 | 47.91 / 52.27 |
| **`specdual_noscreen`** | 0.5210 (6.24) | 0.5472 | 0.8245 | 0.0902 | 0.5233 (5.89) | 0.5318 | 3.416 (**1.111**) | 3.136 / 7.263 | 106.05 / 110.24 |
| **`sc3_bulk`** | 0.5183 (6.37) | 0.5375 | 0.8190 | 0.0716 | 0.2340 (8.63) | 0.3654 | 8.211 (5.684) | 5.304 / 6.823 | 104.09 / 104.09 |
| **`agglomerative`** | 0.4794 (6.71) | 0.4882 | 0.8014 | 0.0886 | 0.4305 (6.37) | 0.4412 | 3.421 (1.842) | 1.061 / 10.713 | 18.39 / 19.91 |
| **`specdual_euconly`** | 0.4712 (6.84) | 0.4990 | 0.8136 | 0.0951 | 0.5095 (6.42) | 0.5299 | 3.389 (1.389) | 2.385 / 4.127 | 69.38 / 73.56 |
| **`kmeans`** | 0.4706 (6.13) | 0.4719 | 0.7768 | 0.1041 | 0.3928 (6.42) | 0.3948 | 2.963 (1.521) | 1.643 / 21.836 | 35.74 / 37.61 |
| **`monti_cc`** | 0.4558 (6.03) | 0.4597 | 0.7738 | 0.1095 | 0.3593 (7.00) | 0.3816 | 3.195 (1.732) | 9.201 / 88.094 | 52.04 / 61.58 |
| **`gmm`** | 0.4499 (6.16) | 0.4666 | 0.7690 | 0.1028 | 0.2224 (8.74) | 0.3351 | 7.068 (5.047) | 1.783 / 22.328 | 36.49 / 41.55 |
| **`spectral`** | 0.3391 (8.37) | 0.3749 | 0.7425 | 0.0962 | 0.4457 (6.05) | 0.4480 | 2.895 (1.211) | **0.219 / 0.403** | **17.72** / 40.45 |
| **`hdbscan`** | 0.1286 (11.03) | 0.1441 | 0.6150 | 0.0454 | 0.1286 (11.21) | 0.1441 | 2.632 (2.737) | 4.215 / 3.929 | 18.76 / **18.76** |
| **`cohirf`** | 0.0857 (10.05) | 0.1260 | 0.6135 | **0.2229** | 0.0706 (10.63) | 0.1091 | 2.932 (1.532) | 0.644 / 1.134 | 30.64 / 39.31 |

*(Plots: `results_v3/figures/fig1_heldout_oracle_vs_estk.png`, `results_v3/figures/fig2_critical_difference_cd.png`.)*

**Key Prospective Generalization Observations:**
1. **`specdual_ec` beats all 9 baselines in mean ARI AND ranks #1 in mean rank (`5.58`) under Oracle `K` (`0.5634`) and leads all 9 baselines under Estimated `K` (`0.5695`), suffering zero Oracle-to-Est-K degradation** (whereas `sc3_bulk` drops `-0.2843` from `0.5183 -> 0.2340` due to `k_abs_err = 5.684`, and `gmm` drops `-0.2275`).
2. **`specdual_ec` is ~1.55x faster than `sc3_bulk` under Oracle `K` (`3.40s` vs `5.30s`) and ~2.9x faster than `safe_hc` (`7.41s` vs `21.62s`) and `11.9x` faster than `monti_cc` (`88.09s`) under Estimated `K`.**
3. **Important Null/Negative Ablation Finding:** On held-out data, **`specdual_uniform` (`0.5676` oracle / `0.5812` est-`K`) slightly outperformed weighted `specdual_ec` (`0.5634` / `0.5695`, `p_raw = 0.5228` oracle / `0.2753` est-`K`)**, demonstrating that `w_m + D_H` partition error weighting added zero held-out gain once feature screening and multi-metric spectral diversity were in place. Conversely, removing screening (`specdual_noscreen`) cost `-0.0423` oracle / `-0.0462` est-`K`, and removing non-Euclidean views (`specdual_euconly`) cost `-0.0921` oracle / `-0.0600` est-`K` (`p_holm_12 = 0.0335` on est-`K`).

---

## 3. Inferential Statistics (`n = 19` Held-Out, Paired Wilcoxon + Holm, Bootstraps & Power)

### 3.1 Held-Out Oracle `K` Pairwise Tests (`specdual_ec` minus Comparator, `n = 19` Datasets)

Unit of analysis = dataset means (`n = 19`). `p_holm_9` corrects across `m = 9` baseline comparisons; `p_holm_12` across all `m = 12` comparators; `p_holm_24` across the full `m = 24` Oracle + Est-`K` family:

| Comparator | Mean Diff (`95%` Bootstrap CI) | Blocked `95%` CI | Cohen `d_z` | Cliff `d` | `W/T/L` | `p_raw` | `p_holm_9` | `p_holm_12` | `p_holm_24` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`hdbscan`** | +0.4347 `[+0.2642, +0.6024]` | `[+0.2681, +0.6050]` | +1.119 | +0.632 | 17/1/1 | 0.0003 | **0.0025** | **0.0033** | **0.0061** | **better** |
| **`cohirf`** | +0.4777 `[+0.2832, +0.6556]` | `[+0.2877, +0.6555]` | +1.151 | +0.651 | 15/0/4 | 0.0008 | **0.0063** | **0.0087** | **0.0166** | **better** |
| **`spectral`** | +0.2243 `[+0.0963, +0.3712]` | `[+0.0921, +0.3721]` | +0.712 | +0.330 | 15/0/4 | 0.0010 | **0.0068** | **0.0097** | **0.0193** | **better** |
| `agglomerative` | +0.0840 `[-0.0319, +0.2102]` | `[-0.0383, +0.2111]` | +0.303 | +0.136 | 10/0/9 | 0.3736 | 1.0000 | 1.0000 | 1.0000 | inconclusive |
| `safe_hc` | +0.0085 `[-0.0647, +0.0827]` | `[-0.0707, +0.0909]` | +0.050 | +0.014 | 10/1/8 | 0.5862 | 1.0000 | 1.0000 | 1.0000 | **equivalent** |
| `kmeans` | +0.0928 `[-0.0378, +0.2404]` | `[-0.0366, +0.2478]` | +0.286 | +0.147 | 10/0/9 | 0.5949 | 1.0000 | 1.0000 | 1.0000 | inconclusive |
| `monti_cc` | +0.1076 `[-0.0300, +0.2719]` | `[-0.0374, +0.2646]` | +0.305 | +0.163 | 10/0/9 | 0.6507 | 1.0000 | 1.0000 | 1.0000 | inconclusive |
| `gmm` | +0.1135 `[-0.0311, +0.2711]` | `[-0.0365, +0.2745]` | +0.316 | +0.219 | 9/0/10 | 0.6794 | 1.0000 | 1.0000 | 1.0000 | inconclusive |
| `sc3_bulk` | +0.0450 `[-0.0273, +0.1294]` | `[-0.0249, +0.1422]` | +0.245 | +0.044 | 8/1/10 | 0.9133 | 1.0000 | 1.0000 | 1.0000 | inconclusive |
| `specdual_euconly` | +0.0921 `[+0.0222, +0.1800]` | `[+0.0188, +0.1856]` | +0.496 | +0.163 | 12/2/5 | 0.0395 | — | 0.3553 | 0.5921 | inconclusive |
| `specdual_noscreen` | +0.0423 `[+0.0028, +0.0974]` | `[-0.0013, +0.1015]` | +0.376 | +0.067 | 13/1/5 | 0.0526 | — | 0.4210 | 0.7367 | inconclusive |
| `specdual_uniform` | -0.0042 `[-0.0193, +0.0087]` | `[-0.0299, +0.0118]` | -0.130 | +0.003 | 7/3/9 | 0.5228 | — | 1.0000 | 1.0000 | **equivalent** |

### 3.2 Held-Out Estimated `K` Pairwise Tests (`specdual_ec` minus Comparator, `n = 19` Datasets)

| Comparator | Mean Diff (`95%` Bootstrap CI) | Blocked `95%` CI | Cohen `d_z` | Cliff `d` | `W/T/L` | `p_raw` | `p_holm_9` | `p_holm_12` | `p_holm_24` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`cohirf`** | +0.4989 `[+0.3335, +0.6550]` | `[+0.3423, +0.6586]` | +1.373 | +0.718 | 16/0/3 | 0.0001 | **0.0011** | **0.0015** | **0.0030** | **better** |
| **`hdbscan`** | +0.4409 `[+0.2782, +0.5991]` | `[+0.2901, +0.6055]` | +1.192 | +0.704 | 18/1/0 | 0.0002 | **0.0016** | **0.0022** | **0.0045** | **better** |
| **`sc3_bulk`** | +0.3355 `[+0.2024, +0.4649]` | `[+0.1983, +0.4626]` | +1.131 | +0.504 | 15/1/3 | 0.0010 | **0.0071** | **0.0101** | **0.0193** | **better** |
| **`gmm`** | +0.3471 `[+0.2026, +0.4946]` | `[+0.1968, +0.4956]` | +1.011 | +0.535 | 15/0/4 | 0.0014 | **0.0085** | **0.0127** | **0.0254** | **better** |
| `monti_cc` | +0.2102 `[+0.0795, +0.3551]` | `[+0.0718, +0.3586]` | +0.642 | +0.352 | 12/0/7 | 0.0323 | 0.1617 | 0.2264 | 0.5175 | inconclusive |
| `agglomerative` | +0.1390 `[+0.0389, +0.2633]` | `[+0.0358, +0.2622]` | +0.548 | +0.208 | 11/0/8 | 0.0663 | 0.2652 | 0.3977 | 0.8617 | inconclusive |
| `spectral` | +0.1238 `[+0.0090, +0.2497]` | `[+0.0161, +0.2470]` | +0.463 | +0.219 | 13/0/6 | 0.0874 | 0.2652 | 0.4371 | 1.0000 | inconclusive |
| `kmeans` | +0.1767 `[+0.0321, +0.3473]` | `[+0.0141, +0.3378]` | +0.500 | +0.285 | 11/0/8 | 0.1819 | 0.3637 | 0.7275 | 1.0000 | inconclusive |
| `safe_hc` | +0.0360 `[-0.0070, +0.0900]` | `[-0.0107, +0.0913]` | +0.314 | +0.039 | 8/1/10 | 0.6791 | 0.6791 | 0.8920 | 1.0000 | inconclusive |
| **`specdual_euconly`** | +0.0600 `[+0.0157, +0.1156]` | `[+0.0099, +0.1152]` | +0.542 | +0.125 | 15/2/2 | 0.0042 | — | **0.0335** | 0.0711 | **better** (`m=12`) |
| `specdual_noscreen` | +0.0462 `[-0.0132, +0.1252]` | `[-0.0143, +0.1319]` | +0.286 | +0.039 | 11/1/7 | 0.4460 | — | 0.8920 | 1.0000 | inconclusive |
| `specdual_uniform` | -0.0116 `[-0.0330, +0.0066]` | `[-0.0386, +0.0086]` | -0.260 | -0.036 | 6/2/11 | 0.2753 | — | 0.8260 | 1.0000 | **equivalent** |

*(Plot: `results_v3/figures/fig3_ablation_and_delta_forest.png`.)*

### 3.3 Statistical Power Analysis (`n = 19` Held-Out vs `n = 42` Combined)

- At **`n = 19`** held-out datasets (`alpha = 0.05` / first-step Holm `0.00556`): statistical power is **`0.541`** for medium effects (`d_z = 0.50`), **`0.909`** (`alpha=0.05`) / **`0.634`** (`alpha=0.0056`) for large effects (`d_z = 0.80`). Thus `n = 19` is well-powered for large gains (`sc3_bulk/gmm` Est-`K`, `spectral/cohirf/hdbscan`) but underpowered for moderate gains (`d_z = 0.25..0.40`, e.g., Oracle `sc3_bulk +0.045`, `kmeans +0.093`).
- Across the **Combined Dev + Held-Out Pool (`n = 42`)**, power reaches **`0.886`** (`d_z = 0.50, alpha = 0.05`) and **`0.999` / `0.985`** (`d_z = 0.80`):
  - **Combined Oracle (`n = 42`, Friedman `chi2 = 79.0861, p = 6.164e-12`, `CD = 2.815`):** `specdual_ec` (`0.4530`, rank 5.39) is statistically `better` (`p_holm_9 < 0.05`) than **`spectral`** (`+0.1521, p_holm9 = 0.0045`), **`cohirf`** (`+0.3427, p_holm9 < 0.0001`), **`hdbscan`** (`+0.3581, p_holm9 < 0.0001`), and ablation **`specdual_euconly`** (`+0.0855, p_holm12 = 0.0049`).
  - **Combined Est-`K` (`n = 42`, Friedman `chi2 = 124.6849, p = 7.169e-21`):** `specdual_ec` (`0.4547`, rank 4.73) is statistically `better` (`p_holm_9 < 0.05`) than **`8` of `9` baselines** (`sc3_bulk +0.2428, p_holm9=0.0001`; `gmm +0.2445, p_holm9<0.0001`; `agglomerative +0.1338, p_holm9=0.0038`; `monti_cc +0.1750, p_holm9=0.0087`; `kmeans +0.1527, p_holm9=0.0458`; `spectral +0.1018, p_holm9=0.0458`; `cohirf +0.3327, p_holm9<0.0001`; `hdbscan +0.3599, p_holm9<0.0001`), plus `specdual_euconly` (`+0.0778, p_holm12=0.0113`), leaving only `safe_hc` (`+0.0722, p_holm9=0.1992`) inconclusive.

---

## 4. Downstream Predictive CV, Held-Out Robustness Curves & Side-by-Side Comparison

### 4.1 Downstream 5-Fold CV Predictive Generalization (First 3 Seeds, Mean Over 19 Held-Out Datasets)

Discovered partitions were evaluated via 5-fold CV with `KNN-5`, `RandomForest-50`, and `LinearSVC` (`results_v3/aggregated/heldout_downstream_summary.csv`):
- **`specdual_ec`** achieved **`0.9197` mean cluster-learnability macro F1** (**#1 overall across all 13 methods**, `0.9326` CV accuracy) and **`0.5095` mean OOF true-label ARI** (`KNN5 = 0.4957`, `LinearSVC = 0.5248`, `RF50 = 0.5081`), closely behind `safe_hc` (`0.5201` OOF ARI, `0.9134` macro F1) and `specdual_uniform` (`0.5160`), and outperforming `sc3_bulk` (`0.4876`), `agglomerative` (`0.4615`), `kmeans` (`0.4394`), `gmm` (`0.4082`), `spectral` (`0.3212`), `hdbscan` (`0.1213`, macro F1 `0.2998` due to collapsed clusters), and `cohirf` (`0.0699`).

### 4.2 Held-Out Perturbation Robustness Curves (`6` Datasets × `6` Corruptions × `3` Seeds)

Mean ARI across perturbed severity levels `[0.25, 0.50, 0.75]` (`results_v3/figures/fig4_heldout_perturbation_curves.png`):

| Perturbation | `specdual_ec` | `safe_hc` | `sc3_bulk` | `spectral` | `kmeans` | Held-Out Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`outliers`** | **0.5417** | 0.2978 | 0.4058 | 0.2795 | 0.1923 | **`specdual_ec` (+0.1359)** |
| **`norm_scale`** | **0.4779** | 0.2861 | 0.4618 | 0.2358 | 0.1507 | **`specdual_ec` (+0.0161)** |
| **`t_noise`** | **0.4747** | 0.3866 | 0.4221 | 0.2372 | 0.2101 | **`specdual_ec` (+0.0526)** |
| **`batch_shift`** | **0.2217** | 0.1968 | 0.1867 | 0.1792 | 0.1442 | **`specdual_ec` (+0.0249)** |
| **`gaussian`** | 0.4211 | **0.4502** | 0.3932 | 0.2426 | 0.2066 | `safe_hc` (+0.0291) |
| **`dropout`** | 0.3236 | **0.4690** | 0.4134 | 0.2270 | 0.1883 | `safe_hc` (+0.1454 over `specdual_ec`) |

### 4.3 Development (`n=23`) vs Held-Out (`n=19`) vs Combined (`n=42`) Summary

| Method | Dev Oracle (`23`) | Held-Out Oracle (`19`) | Combined Oracle (`42`) | Dev Est-`K` (`23`) | Held-Out Est-`K` (`19`) | Combined Est-`K` (`42`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`specdual_ec`** | **0.3617** | 0.5634 | 0.4530 | **0.3600** | 0.5695 | 0.4547 |
| **`specdual_uniform`** | 0.3594 | **0.5676** | **0.4536** | 0.3536 | **0.5812** | **0.4565** |
| **`safe_hc`** | 0.2708 | 0.5549 | 0.3993 | 0.2578 | 0.5335 | 0.3826 |
| **`sc3_bulk`** | 0.3054 | 0.5183 | 0.4017 | 0.1938 | 0.2340 | 0.2120 |
| **`spectral`** | 0.2693 | 0.3391 | 0.3009 | 0.2764 | 0.4457 | 0.3530 |
| **`agglomerative`** | 0.2469 | 0.4794 | 0.3521 | 0.2305 | 0.4305 | 0.3210 |
| **`gmm`** | 0.2453 | 0.4499 | 0.3379 | 0.2002 | 0.2224 | 0.2102 |
| **`kmeans`** | 0.2115 | 0.4706 | 0.3287 | 0.2272 | 0.3928 | 0.3021 |
| **`monti_cc`** | 0.2215 | 0.4558 | 0.3275 | 0.2140 | 0.3593 | 0.2797 |
| **`cohirf`** | 0.1306 | 0.0857 | 0.1103 | 0.1646 | 0.0706 | 0.1221 |
| **`hdbscan`** | 0.0670 | 0.1286 | 0.0949 | 0.0670 | 0.1286 | 0.0949 |

`SpecDualEC` cleanly generalized from development (`#1`) to brand-new held-out data (`#1` among all 9 baselines in both Oracle `K` and Est-`K`), reversing old NACC's Dev-to-Held-Out generalization collapse.
