# External 60-Dataset Benchmark Comparison (`DMSC_GLS_Datasets.zip`)

Evaluated across **60 datasets** (`47` real cohorts + `13` synthetic datasets) without silent skipping.

## 1. Discovered Methods & Zero-Label-Leakage Audit

- **Primary Algorithm (`src/newalgo/specdual_ec.py`):** `specdual_ec` (`SpecDualEC(variant='full')`) + 3 matched ablations (`specdual_noscreen`, `specdual_uniform`, `specdual_euconly`). Supports both `fixed_k` (`n_clusters=k_true`) and `unknown_k` (`n_clusters=None` via single-pass cached spectral bank PAC + fixed-geometry Silhouette `q_score`).
- **9 MP3 Comparison Baselines (`src/newalgo/baselines_v3.py`):** `sc3_bulk`, `gmm`, `agglomerative`, `kmeans`, `monti_cc`, `safe_hc`, `spectral`, `cohirf`, `hdbscan`. All 9 support both `fixed_k` and `unknown_k`.
- **Key Legacy NACC & Linear-Time Comparators (`src/nacc/pipeline.py`, `src/extensions_v2/`):** `NACC_V6_filter`, `NACC_V6_hybrid`, `NACC_Auto` (encapsulating `G4`/`G5`/`G6` regime gating), and `NACC_Scalable` ($O(n)$ anchor-bipartite NACC). These support `fixed_k` (`n_clusters=k_true`). *(Note: redundant classical aliases `KMeans`, `GMM`, `Hierarchical_Ward`, `Spectral`, `NACC_V1` from MP1/MP2 map directly to the MP3 baselines above; bootstrap reliability auditors `NACC_G7_BootstrapFP` and `NACC_C4_BCaFP` are post-hoc CI estimators rather than standalone clusterers.)*
- **Exact vs. $O(n)$ Landmark Protocol:** All `54` datasets with $n \le 3{,}000$ run the **exact unmodified algorithms** (`used_landmark_wrapper=False`). Strictly when $n > 3{,}000$ (6 cohorts: `cifar10`, `covertype`, `dry_bean`, `har`, `thyroid_ann`, `unsw_nb15`), quadratic $O(n^2)/O(n^3)$ methods (`specdual_*`, `sc3_bulk`, `safe_hc`, `monti_cc`, `spectral`, `agglomerative`, `NACC_V6_*`, `NACC_Auto`, plus `NACC_Scalable` for $n > 15{,}000$) activate a seed-matched **$O(n)$ Landmark Out-of-Sample wrapper** ($m = 1{,}500$ uniform landmarks, chunked nearest-centroid assignment, `258` total landmarked runs logged via `used_landmark_wrapper=True, landmark_m=1500`). Native $O(n)$ methods (`kmeans`, `gmm`, `cohirf`, `hdbscan`) run on full $N$, with a `2,000`-sample Silhouette evaluation for `kmeans`/`cohirf` under `unknown_k` when $n > 3{,}000$.
- **Zero-Label-Leakage Verification:** Median imputation (`SimpleImputer`), zero-variance pruning (`std > 1e-12`), and `StandardScaler` are fit strictly on `X` alone (`preprocess_features`); `labels.csv` (`y_true`) is passed strictly post-hoc to `adjusted_rand_score` and `normalized_mutual_info_score` after `model.fit()` completes.

## 2. Hardware Telemetry & Dynamic Worker Configuration

| Telemetry Field | Measured Value |
| :--- | :--- |
| Platform / Python | `Windows-10-10.0.26300-SP0` / `3.11.0` |
| CPU Cores | 14 physical / 20 logical |
| CPU Utilization at Start | 9.2% |
| System RAM | 15.64 GB total / 6.36 GB available (59.3% used) |
| CPU Temperature Sensors | unavailable (psutil.sensors_temperatures unsupported on Windows; ACPI ThermalZone inaccessible without elevation; Win32_TemperatureProbe empty) |
| GPU Telemetry | `NVIDIA GeForce RTX 4060 Laptop GPU, 55, 8188 MiB, 6760 MiB` |
| BLAS Threads | `OMP=1`, `MKL=1`, `OPENBLAS=1`, `NUMEXPR=1` |
| Dynamic Workers | `workers=3` for normal cohorts ($n < 1{,}700$, `3` seeds: `42..44`); `workers=1` (sequential subprocesses, `720s` timeout / `240s` `hdbscan` on $\ge 50\text{k}$, `5,400 MB` RSS cap) for $n \ge 1{,}700$ (`2` seeds: `42..43`) |

## 3. Non-Completed / Boundary Status Log (No Dataset Silently Skipped)

Total planned runs logged in `results/external_60ds_raw.csv`: **5190** (`5002` `ok`, `174` `all_noise`, `0` `memory_limit`, `14` `timeout`, `0` `error`).

| k_mode | method | status | runs | datasets |
| --- | --- | --- | --- | --- |
| fixed_k | hdbscan | all_noise | 87 | ap_colon_lung, ap_lung_kidney, ap_ovary_kidney, ap_ovary_lung, ap_prostate_lung, ap_prostate_ovary, arrhythmia, breast_cancer_wdbc, breast_chin, breast_vantveer, chemo_taxane, cns_pomeroy, gcm_ramaswamy, lung_bhattacharjee, lung_gordon, lymphoma9, mol_promoters, ovarian, parkinsons, prostate_singh, synth_hetero_reliability, synth_highdim_tnoise, synth_imbalanced_omics, synth_nonlinear_manifold, synth_sparse_highdim, synth_v3_heavytail, synth_v3_imbalanced, synth_v3_nonlinear, synth_v3_sparse |
| fixed_k | hdbscan | timeout | 6 | cifar10, covertype, unsw_nb15 |
| unknown_k | gmm | timeout | 2 | unsw_nb15 |
| unknown_k | hdbscan | all_noise | 87 | ap_colon_lung, ap_lung_kidney, ap_ovary_kidney, ap_ovary_lung, ap_prostate_lung, ap_prostate_ovary, arrhythmia, breast_cancer_wdbc, breast_chin, breast_vantveer, chemo_taxane, cns_pomeroy, gcm_ramaswamy, lung_bhattacharjee, lung_gordon, lymphoma9, mol_promoters, ovarian, parkinsons, prostate_singh, synth_hetero_reliability, synth_highdim_tnoise, synth_imbalanced_omics, synth_nonlinear_manifold, synth_sparse_highdim, synth_v3_heavytail, synth_v3_imbalanced, synth_v3_nonlinear, synth_v3_sparse |
| unknown_k | hdbscan | timeout | 6 | cifar10, covertype, unsw_nb15 |

## 4.1 Overall Ranking Table — Fixed-$K$ (`n_clusters = k_true`, 17 Methods)

*Intent-to-Cluster (ITC): runs with `status != 'ok'` (`all_noise`, `memory_limit`, `timeout`, `error`) count as `ARI = 0`, `NMI = 0`. Dataset means are computed first so all 60 datasets carry equal weight `1/60`. `|K-K_hat| MAE` and `Mean Runtime` (in seconds) average over completed runs.*

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| specdual_uniform | 7.07 | 0.4241 | 0.3464 | 0.4671 | 0.000 | 1.76 | 60/60 (173/173) |
| specdual_noscreen | 7.17 | 0.4182 | 0.3311 | 0.4565 | 0.000 | 1.84 | 60/60 (173/173) |
| specdual_ec | 7.42 | 0.4234 | 0.3325 | 0.4632 | 0.000 | 2.01 | 60/60 (173/173) |
| NACC_Auto | 7.75 | 0.4357 | 0.4640 | 0.4728 | 0.000 | 7.76 | 60/60 (173/173) |
| safe_hc | 7.78 | 0.3904 | 0.2549 | 0.4239 | 0.000 | 3.34 | 60/60 (173/173) |
| NACC_Scalable | 7.96 | 0.3723 | 0.3121 | 0.4175 | 0.000 | 6.38 | 60/60 (173/173) |
| gmm | 8.85 | 0.3236 | 0.1971 | 0.3603 | 0.000 | 2.13 | 60/60 (173/173) |
| NACC_V6_filter | 8.88 | 0.3750 | 0.3386 | 0.4189 | 0.000 | 3.86 | 60/60 (173/173) |
| monti_cc | 8.93 | 0.3165 | 0.1695 | 0.3531 | 0.000 | 2.16 | 60/60 (173/173) |
| NACC_V6_hybrid | 9.07 | 0.3643 | 0.2469 | 0.4099 | 0.000 | 8.50 | 60/60 (173/173) |
| sc3_bulk | 9.08 | 0.3590 | 0.2362 | 0.3979 | 0.000 | 1.27 | 60/60 (173/173) |
| spectral | 9.10 | 0.3302 | 0.1493 | 0.3697 | 0.000 | 0.09 | 60/60 (173/173) |
| specdual_euconly | 9.17 | 0.3639 | 0.2349 | 0.4090 | 0.000 | 1.16 | 60/60 (173/173) |
| kmeans | 9.18 | 0.3253 | 0.1743 | 0.3610 | 0.000 | 1.28 | 60/60 (173/173) |
| agglomerative | 9.22 | 0.3460 | 0.2139 | 0.3765 | 0.000 | 0.17 | 60/60 (173/173) |
| cohirf | 12.90 | 0.1244 | 0.0240 | 0.1862 | 0.000 | 2.77 | 60/60 (173/173) |
| hdbscan | 13.47 | 0.1149 | 0.0000 | 0.1515 | 2.286 | 3.99 | 28/60 (80/173) |

## 4.2 Overall Ranking Table — Unknown-$K$ (`n_clusters = None`, 13 Methods)

*Intent-to-Cluster (ITC): runs with `status != 'ok'` (`all_noise`, `memory_limit`, `timeout`, `error`) count as `ARI = 0`, `NMI = 0`. Dataset means are computed first so all 60 datasets carry equal weight `1/60`. `|K-K_hat| MAE` and `Mean Runtime` (in seconds) average over completed runs.*

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| specdual_uniform | 4.81 | 0.4239 | 0.3525 | 0.4861 | 2.042 | 4.14 | 60/60 (173/173) |
| specdual_ec | 4.98 | 0.4298 | 0.3304 | 0.4791 | 1.950 | 5.81 | 60/60 (173/173) |
| safe_hc | 5.22 | 0.3726 | 0.2670 | 0.4547 | 2.739 | 25.11 | 60/60 (173/173) |
| specdual_noscreen | 5.45 | 0.4147 | 0.3077 | 0.4564 | 1.711 | 5.74 | 60/60 (173/173) |
| specdual_euconly | 5.81 | 0.3701 | 0.3093 | 0.4218 | 2.033 | 2.87 | 60/60 (173/173) |
| spectral | 6.24 | 0.3506 | 0.3032 | 0.4003 | 1.967 | 0.16 | 60/60 (173/173) |
| agglomerative | 7.04 | 0.3165 | 0.2023 | 0.3511 | 1.767 | 1.83 | 60/60 (173/173) |
| kmeans | 7.07 | 0.3047 | 0.1796 | 0.3334 | 1.589 | 11.78 | 60/60 (173/173) |
| monti_cc | 7.58 | 0.2762 | 0.2191 | 0.3215 | 1.761 | 17.75 | 60/60 (173/173) |
| sc3_bulk | 7.64 | 0.2360 | 0.1741 | 0.3795 | 5.683 | 1.74 | 60/60 (173/173) |
| gmm | 8.36 | 0.2336 | 0.1737 | 0.3342 | 3.927 | 10.95 | 59/60 (171/173) |
| hdbscan | 10.40 | 0.1149 | 0.0000 | 0.1515 | 2.286 | 4.00 | 28/60 (80/173) |
| cohirf | 10.41 | 0.1136 | 0.0074 | 0.1538 | 1.825 | 2.71 | 60/60 (173/173) |

## 5. Subgroup Comparison Tables

### 5.1 High-D Omics (`p > n`, 30 Real Cohorts)

**fixed_k:**

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| specdual_uniform | 6.67 | 0.3868 | 0.2748 | 0.4156 | 0.000 | 1.65 | 30/30 (90/90) |
| specdual_noscreen | 6.82 | 0.3825 | 0.2979 | 0.4067 | 0.000 | 1.54 | 30/30 (90/90) |
| NACC_Scalable | 7.00 | 0.4155 | 0.4220 | 0.4454 | 0.000 | 7.00 | 30/30 (90/90) |
| specdual_ec | 7.08 | 0.3800 | 0.2801 | 0.4072 | 0.000 | 1.81 | 30/30 (90/90) |
| NACC_Auto | 7.47 | 0.4191 | 0.4951 | 0.4406 | 0.000 | 10.42 | 30/30 (90/90) |
| NACC_V6_filter | 7.95 | 0.4070 | 0.4578 | 0.4342 | 0.000 | 5.15 | 30/30 (90/90) |
| NACC_V6_hybrid | 8.32 | 0.4021 | 0.4675 | 0.4315 | 0.000 | 9.84 | 30/30 (90/90) |
| specdual_euconly | 9.07 | 0.3237 | 0.1966 | 0.3497 | 0.000 | 1.41 | 30/30 (90/90) |
| spectral | 9.27 | 0.2976 | 0.1700 | 0.3205 | 0.000 | 0.10 | 30/30 (90/90) |
| gmm | 9.35 | 0.3157 | 0.1849 | 0.3367 | 0.000 | 0.66 | 30/30 (90/90) |
| kmeans | 9.40 | 0.3216 | 0.2138 | 0.3422 | 0.000 | 0.65 | 30/30 (90/90) |
| safe_hc | 9.42 | 0.3507 | 0.1807 | 0.3722 | 0.000 | 1.71 | 30/30 (90/90) |
| monti_cc | 9.53 | 0.3005 | 0.1585 | 0.3253 | 0.000 | 3.77 | 30/30 (90/90) |
| agglomerative | 9.60 | 0.3354 | 0.1606 | 0.3525 | 0.000 | 0.29 | 30/30 (90/90) |
| sc3_bulk | 9.60 | 0.3046 | 0.1840 | 0.3318 | 0.000 | 1.04 | 30/30 (90/90) |
| hdbscan | 12.63 | 0.1304 | 0.0000 | 0.1528 | 0.615 | 2.50 | 13/30 (39/90) |
| cohirf | 13.83 | 0.0425 | 0.0008 | 0.0911 | 0.000 | 0.48 | 30/30 (90/90) |

**unknown_k:**

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| specdual_ec | 4.77 | 0.3785 | 0.2614 | 0.4207 | 1.889 | 3.79 | 30/30 (90/90) |
| spectral | 4.93 | 0.3767 | 0.2777 | 0.3744 | 1.267 | 0.16 | 30/30 (90/90) |
| specdual_uniform | 5.12 | 0.3440 | 0.2677 | 0.4050 | 2.300 | 3.17 | 30/30 (90/90) |
| safe_hc | 5.42 | 0.3293 | 0.2062 | 0.3999 | 2.644 | 13.56 | 30/30 (90/90) |
| specdual_noscreen | 5.57 | 0.3647 | 0.2811 | 0.3999 | 1.522 | 3.63 | 30/30 (90/90) |
| specdual_euconly | 5.57 | 0.3562 | 0.2791 | 0.3893 | 1.789 | 2.30 | 30/30 (90/90) |
| kmeans | 6.98 | 0.2986 | 0.2235 | 0.3169 | 1.400 | 8.13 | 30/30 (90/90) |
| agglomerative | 7.07 | 0.3072 | 0.1924 | 0.3291 | 1.633 | 3.18 | 30/30 (90/90) |
| monti_cc | 7.35 | 0.2762 | 0.2718 | 0.3088 | 1.478 | 32.08 | 30/30 (90/90) |
| sc3_bulk | 8.30 | 0.1439 | 0.1528 | 0.3031 | 7.167 | 1.88 | 30/30 (90/90) |
| gmm | 9.23 | 0.1719 | 0.1476 | 0.2793 | 4.811 | 8.24 | 30/30 (90/90) |
| hdbscan | 9.68 | 0.1304 | 0.0000 | 0.1528 | 0.615 | 2.46 | 13/30 (39/90) |
| cohirf | 11.02 | 0.0462 | 0.0049 | 0.0794 | 1.500 | 0.71 | 30/30 (90/90) |

### 5.2 Clinical / UCI Tabular (`n < 10,000, p <= n`, 12 Real Cohorts)

**fixed_k:**

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gmm | 5.83 | 0.3476 | 0.2280 | 0.3941 | 0.000 | 0.08 | 12/12 (34/34) |
| safe_hc | 6.67 | 0.3595 | 0.2233 | 0.4161 | 0.000 | 5.63 | 12/12 (34/34) |
| spectral | 6.92 | 0.3403 | 0.2259 | 0.4155 | 0.000 | 0.06 | 12/12 (34/34) |
| agglomerative | 7.67 | 0.3527 | 0.2313 | 0.3935 | 0.000 | 0.03 | 12/12 (34/34) |
| monti_cc | 8.04 | 0.3243 | 0.1813 | 0.3879 | 0.000 | 0.51 | 12/12 (34/34) |
| kmeans | 8.62 | 0.3115 | 0.1671 | 0.3762 | 0.000 | 0.06 | 12/12 (34/34) |
| specdual_noscreen | 8.67 | 0.3287 | 0.2269 | 0.4012 | 0.000 | 2.32 | 12/12 (34/34) |
| specdual_uniform | 8.75 | 0.3463 | 0.2729 | 0.4201 | 0.000 | 2.03 | 12/12 (34/34) |
| specdual_ec | 8.88 | 0.3500 | 0.2900 | 0.4182 | 0.000 | 2.46 | 12/12 (34/34) |
| NACC_V6_hybrid | 9.04 | 0.3209 | 0.3114 | 0.3822 | 0.000 | 7.34 | 12/12 (34/34) |
| NACC_Scalable | 9.21 | 0.3065 | 0.2973 | 0.3800 | 0.000 | 4.37 | 12/12 (34/34) |
| sc3_bulk | 10.00 | 0.2740 | 0.1407 | 0.3299 | 0.000 | 1.62 | 12/12 (34/34) |
| cohirf | 10.17 | 0.2071 | 0.1114 | 0.2881 | 0.000 | 0.61 | 12/12 (34/34) |
| NACC_Auto | 10.38 | 0.3064 | 0.2906 | 0.3852 | 0.000 | 5.38 | 12/12 (34/34) |
| NACC_V6_filter | 10.54 | 0.3104 | 0.2822 | 0.3769 | 0.000 | 2.64 | 12/12 (34/34) |
| specdual_euconly | 10.92 | 0.3078 | 0.2713 | 0.3959 | 0.000 | 0.95 | 12/12 (34/34) |
| hdbscan | 12.71 | 0.1667 | 0.0024 | 0.2539 | 5.333 | 0.13 | 9/12 (25/34) |

**unknown_k:**

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| specdual_uniform | 5.29 | 0.3859 | 0.3105 | 0.4321 | 1.528 | 5.59 | 12/12 (34/34) |
| safe_hc | 5.50 | 0.3260 | 0.2409 | 0.3895 | 3.153 | 42.58 | 12/12 (34/34) |
| specdual_noscreen | 5.75 | 0.3386 | 0.0829 | 0.3592 | 1.875 | 8.73 | 12/12 (34/34) |
| agglomerative | 6.00 | 0.3422 | 0.2586 | 0.3923 | 2.708 | 0.37 | 12/12 (34/34) |
| specdual_ec | 6.04 | 0.3626 | 0.3075 | 0.4111 | 2.042 | 8.76 | 12/12 (34/34) |
| kmeans | 6.67 | 0.3204 | 0.2213 | 0.3543 | 2.444 | 0.71 | 12/12 (34/34) |
| specdual_euconly | 7.00 | 0.2926 | 0.1938 | 0.3584 | 2.333 | 3.77 | 12/12 (34/34) |
| gmm | 7.00 | 0.2669 | 0.1669 | 0.3662 | 4.250 | 0.73 | 12/12 (34/34) |
| monti_cc | 7.08 | 0.2963 | 0.1837 | 0.3404 | 3.014 | 3.35 | 12/12 (34/34) |
| cohirf | 7.67 | 0.1837 | 0.0841 | 0.2266 | 2.681 | 0.69 | 12/12 (34/34) |
| spectral | 7.92 | 0.2764 | 0.1616 | 0.3630 | 3.083 | 0.16 | 12/12 (34/34) |
| sc3_bulk | 8.92 | 0.2306 | 0.1477 | 0.3235 | 3.917 | 1.70 | 12/12 (34/34) |
| hdbscan | 10.17 | 0.1667 | 0.0024 | 0.2539 | 5.333 | 0.12 | 9/12 (25/34) |

### 5.3 Large-N (`n >= 10,000`, 5 Real Cohorts)

**fixed_k:**

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| safe_hc | 3.40 | 0.4867 | 0.4487 | 0.5102 | 0.000 | 12.85 | 5/5 (10/10) |
| monti_cc | 5.00 | 0.4624 | 0.3941 | 0.4912 | 0.000 | 1.47 | 5/5 (10/10) |
| kmeans | 5.20 | 0.4796 | 0.4196 | 0.5031 | 0.000 | 11.22 | 5/5 (10/10) |
| specdual_noscreen | 6.00 | 0.4013 | 0.4506 | 0.4606 | 0.000 | 6.46 | 5/5 (10/10) |
| agglomerative | 6.20 | 0.4621 | 0.4048 | 0.4961 | 0.000 | 0.22 | 5/5 (10/10) |
| specdual_ec | 7.40 | 0.4363 | 0.4666 | 0.4967 | 0.000 | 6.34 | 5/5 (10/10) |
| specdual_uniform | 7.80 | 0.3873 | 0.4568 | 0.4716 | 0.000 | 5.60 | 5/5 (10/10) |
| NACC_Auto | 8.80 | 0.3739 | 0.2727 | 0.4410 | 0.000 | 10.90 | 5/5 (10/10) |
| NACC_Scalable | 9.00 | 0.4071 | 0.3374 | 0.4653 | 0.000 | 15.10 | 5/5 (10/10) |
| spectral | 9.60 | 0.3844 | 0.4457 | 0.4579 | 0.000 | 0.22 | 5/5 (10/10) |
| specdual_euconly | 10.00 | 0.3740 | 0.4261 | 0.4508 | 0.000 | 2.76 | 5/5 (10/10) |
| NACC_V6_filter | 10.20 | 0.4344 | 0.4523 | 0.4807 | 0.000 | 7.25 | 5/5 (10/10) |
| gmm | 10.60 | 0.3561 | 0.2599 | 0.4435 | 0.000 | 21.40 | 5/5 (10/10) |
| NACC_V6_hybrid | 11.20 | 0.3601 | 0.3626 | 0.4378 | 0.000 | 11.59 | 5/5 (10/10) |
| sc3_bulk | 11.60 | 0.3526 | 0.3231 | 0.4298 | 0.000 | 4.28 | 5/5 (10/10) |
| cohirf | 15.00 | 0.2628 | 0.3013 | 0.3582 | 0.000 | 27.68 | 5/5 (10/10) |
| hdbscan | 16.00 | 0.0703 | 0.0000 | 0.1298 | 2.500 | 39.02 | 2/5 (4/10) |

**unknown_k:**

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kmeans | 4.20 | 0.3877 | 0.3296 | 0.4538 | 2.200 | 90.00 | 5/5 (10/10) |
| sc3_bulk | 5.00 | 0.3591 | 0.3831 | 0.4546 | 2.800 | 4.49 | 5/5 (10/10) |
| safe_hc | 5.00 | 0.3254 | 0.3299 | 0.4660 | 3.500 | 89.12 | 5/5 (10/10) |
| monti_cc | 5.40 | 0.2768 | 0.2986 | 0.3886 | 3.500 | 8.20 | 5/5 (10/10) |
| agglomerative | 6.20 | 0.3455 | 0.3300 | 0.4117 | 2.900 | 1.72 | 5/5 (10/10) |
| specdual_uniform | 6.20 | 0.3226 | 0.2733 | 0.4404 | 3.300 | 12.82 | 5/5 (10/10) |
| specdual_ec | 6.30 | 0.2861 | 0.1555 | 0.3986 | 4.300 | 20.18 | 5/5 (10/10) |
| specdual_noscreen | 6.40 | 0.3099 | 0.2782 | 0.4241 | 4.500 | 20.37 | 5/5 (10/10) |
| spectral | 6.60 | 0.3140 | 0.3299 | 0.4434 | 3.200 | 0.52 | 5/5 (10/10) |
| gmm | 7.50 | 0.3410 | 0.3258 | 0.4376 | 2.500 | 96.29 | 4/5 (8/10) |
| specdual_euconly | 8.30 | 0.2586 | 0.1382 | 0.3703 | 4.400 | 9.14 | 5/5 (10/10) |
| cohirf | 11.60 | 0.1737 | 0.0070 | 0.2517 | 3.200 | 25.06 | 5/5 (10/10) |
| hdbscan | 12.30 | 0.0703 | 0.0000 | 0.1298 | 2.500 | 39.30 | 2/5 (4/10) |

### 5.4 Synthetic Suite (13 Cohorts)

**fixed_k:**

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NACC_Auto | 5.58 | 0.6173 | 0.8865 | 0.6403 | 0.000 | 2.64 | 13/13 (39/39) |
| sc3_bulk | 6.08 | 0.5655 | 0.7780 | 0.6009 | 0.000 | 0.31 | 13/13 (39/39) |
| specdual_uniform | 6.15 | 0.5959 | 0.9076 | 0.6278 | 0.000 | 0.28 | 13/13 (39/39) |
| safe_hc | 6.73 | 0.4736 | 0.2061 | 0.5172 | 0.000 | 1.35 | 13/13 (39/39) |
| specdual_ec | 6.85 | 0.5862 | 0.9120 | 0.6213 | 0.000 | 0.36 | 13/13 (39/39) |
| specdual_noscreen | 7.08 | 0.5896 | 0.9172 | 0.6208 | 0.000 | 0.33 | 13/13 (39/39) |
| specdual_euconly | 7.46 | 0.5045 | 0.5191 | 0.5421 | 0.000 | 0.14 | 13/13 (39/39) |
| NACC_Scalable | 8.62 | 0.3200 | 0.1654 | 0.3692 | 0.000 | 3.45 | 13/13 (39/39) |
| NACC_V6_filter | 9.00 | 0.3382 | 0.1777 | 0.3986 | 0.000 | 0.72 | 13/13 (39/39) |
| gmm | 9.81 | 0.3073 | 0.1964 | 0.3517 | 0.000 | 0.03 | 13/13 (39/39) |
| monti_cc | 9.85 | 0.2901 | 0.1215 | 0.3318 | 0.000 | 0.21 | 13/13 (39/39) |
| NACC_V6_hybrid | 10.00 | 0.3189 | 0.1565 | 0.3747 | 0.000 | 5.27 | 13/13 (39/39) |
| spectral | 10.54 | 0.3752 | 0.1113 | 0.4068 | 0.000 | 0.03 | 13/13 (39/39) |
| kmeans | 10.73 | 0.2871 | 0.1616 | 0.3360 | 0.000 | 0.03 | 13/13 (39/39) |
| agglomerative | 10.92 | 0.3195 | 0.1616 | 0.3700 | 0.000 | 0.01 | 13/13 (39/39) |
| cohirf | 12.46 | 0.1840 | 0.0515 | 0.2454 | 0.000 | 0.45 | 13/13 (39/39) |
| hdbscan | 15.15 | 0.0485 | 0.0000 | 0.0623 | 0.750 | 0.03 | 4/13 (12/39) |

**unknown_k:**

| Method | Mean Rank | Mean ARI | Median ARI | Mean NMI | |K-K_hat| MAE | Mean Runtime | Completion Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| specdual_uniform | 3.12 | 0.6824 | 0.9076 | 0.7405 | 1.436 | 1.71 | 13/13 (39/39) |
| specdual_ec | 4.00 | 0.6654 | 0.9076 | 0.7078 | 1.103 | 2.21 | 13/13 (39/39) |
| specdual_euconly | 4.31 | 0.5164 | 0.5741 | 0.5749 | 1.410 | 0.94 | 13/13 (39/39) |
| specdual_noscreen | 4.54 | 0.6407 | 0.9216 | 0.6891 | 0.923 | 2.19 | 13/13 (39/39) |
| safe_hc | 4.58 | 0.5339 | 0.5691 | 0.6370 | 2.282 | 11.03 | 13/13 (39/39) |
| sc3_bulk | 5.96 | 0.4062 | 0.3754 | 0.5784 | 5.000 | 0.41 | 13/13 (39/39) |
| spectral | 7.58 | 0.3728 | 0.3397 | 0.4779 | 2.077 | 0.04 | 13/13 (39/39) |
| gmm | 7.92 | 0.3040 | 0.2847 | 0.3913 | 2.026 | 0.37 | 13/13 (39/39) |
| agglomerative | 8.27 | 0.3032 | 0.1204 | 0.3408 | 0.769 | 0.11 | 13/13 (39/39) |
| kmeans | 8.73 | 0.2723 | 0.0975 | 0.3059 | 1.000 | 0.32 | 13/13 (39/39) |
| monti_cc | 9.38 | 0.2577 | 0.0829 | 0.3074 | 0.590 | 1.64 | 13/13 (39/39) |
| cohirf | 11.08 | 0.1814 | 0.0407 | 0.2205 | 1.256 | 0.61 | 13/13 (39/39) |
| hdbscan | 11.54 | 0.0485 | 0.0000 | 0.0623 | 0.750 | 0.03 | 4/13 (12/39) |

## 6. Pairwise Wilcoxon Signed-Rank Tests with Holm-Bonferroni Correction (`specdual_ec` vs. Each Baseline)

*Unit of analysis: dataset-level mean ARI (ITC), `n = 60` datasets (also reported on `n = 55` cohorts with `n < 10,000` where `specdual_ec` is within RAM limits).*

### 6.1 fixed_k — All 60 Datasets (ITC, `n = 60`)

| Comparator | Family | W / T / L | Mean dARI | Wilcoxon W | p_raw | p_holm | Verdict (a=0.05) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hdbscan | baseline_v3 | 50 / 2 / 8 | +0.3085 | 119.0 | 1.181e-08 | 1.89e-07 | specdual_ec BETTER |
| cohirf | baseline_v3 | 48 / 0 / 12 | +0.2989 | 176.0 | 5.321e-08 | 7.982e-07 | specdual_ec BETTER |
| specdual_euconly | ablation | 37 / 8 / 15 | +0.0595 | 326.0 | 0.000947 | 0.01326 | specdual_ec BETTER |
| spectral | baseline_v3 | 36 / 3 / 21 | +0.0932 | 488.0 | 0.007157 | 0.09304 | no significant diff |
| sc3_bulk | baseline_v3 | 34 / 4 / 22 | +0.0644 | 500.0 | 0.01507 | 0.1808 | no significant diff |
| kmeans | baseline_v3 | 33 / 2 / 25 | +0.0981 | 586.0 | 0.03693 | 0.4062 | no significant diff |
| monti_cc | baseline_v3 | 32 / 2 / 26 | +0.1069 | 609.0 | 0.05633 | 0.4212 | no significant diff |
| gmm | baseline_v3 | 34 / 1 / 25 | +0.0997 | 624.0 | 0.04884 | 0.4212 | no significant diff |
| agglomerative | baseline_v3 | 35 / 2 / 23 | +0.0774 | 593.0 | 0.04212 | 0.4212 | no significant diff |
| NACC_V6_hybrid | nacc_v1 | 36 / 3 / 21 | +0.0590 | 573.0 | 0.044 | 0.4212 | no significant diff |
| NACC_V6_filter | nacc_v1 | 34 / 3 / 23 | +0.0483 | 631.0 | 0.1204 | 0.7221 | no significant diff |
| NACC_Scalable | nacc_v2_scalable | 31 / 3 / 26 | +0.0510 | 725.0 | 0.42 | 1 | no significant diff |
| safe_hc | baseline_v3 | 29 / 3 / 28 | +0.0329 | 711.0 | 0.3588 | 1 | no significant diff |
| specdual_noscreen | ablation | 25 / 6 / 29 | +0.0052 | 681.0 | 0.5964 | 1 | no significant diff |
| specdual_uniform | ablation | 23 / 11 / 26 | -0.0007 | 596.0 | 0.8747 | 1 | no significant diff |
| NACC_Auto | nacc_v2 | 29 / 5 / 26 | -0.0124 | 753.0 | 0.8867 | 1 | no significant diff |

### 6.2 fixed_k — Non-Large-$N$ Feasible Cohorts (`n < 10,000`, `n = 55`)

| Comparator | Family | W / T / L | Mean dARI | Wilcoxon W | p_raw | p_holm | Verdict (a=0.05) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hdbscan | baseline_v3 | 45 / 2 / 8 | +0.3032 | 114.0 | 1.008e-07 | 1.613e-06 | specdual_ec BETTER |
| cohirf | baseline_v3 | 43 / 0 / 12 | +0.3103 | 168.0 | 4.562e-07 | 6.843e-06 | specdual_ec BETTER |
| specdual_euconly | ablation | 34 / 8 / 13 | +0.0592 | 254.0 | 0.0007587 | 0.01062 | specdual_ec BETTER |
| spectral | baseline_v3 | 33 / 3 / 19 | +0.0969 | 398.0 | 0.008046 | 0.1046 | no significant diff |
| kmeans | baseline_v3 | 31 / 2 / 22 | +0.1109 | 450.0 | 0.01875 | 0.225 | no significant diff |
| agglomerative | baseline_v3 | 33 / 2 / 20 | +0.0868 | 456.0 | 0.0216 | 0.2376 | no significant diff |
| monti_cc | baseline_v3 | 31 / 2 / 22 | +0.1190 | 476.0 | 0.03399 | 0.3399 | no significant diff |
| sc3_bulk | baseline_v3 | 30 / 4 / 21 | +0.0626 | 448.0 | 0.04387 | 0.3949 | no significant diff |
| gmm | baseline_v3 | 31 / 1 / 23 | +0.1015 | 540.0 | 0.08123 | 0.6499 | no significant diff |
| NACC_V6_hybrid | nacc_v1 | 32 / 3 / 20 | +0.0574 | 511.0 | 0.105 | 0.7351 | no significant diff |
| NACC_V6_filter | nacc_v1 | 30 / 3 / 22 | +0.0525 | 536.0 | 0.1635 | 0.9811 | no significant diff |
| safe_hc | baseline_v3 | 28 / 3 / 24 | +0.0405 | 538.0 | 0.1691 | 0.9811 | no significant diff |
| NACC_Scalable | nacc_v2_scalable | 28 / 3 / 24 | +0.0530 | 617.0 | 0.512 | 1 | no significant diff |
| specdual_noscreen | ablation | 23 / 6 / 26 | +0.0024 | 560.0 | 0.608 | 1 | no significant diff |
| specdual_uniform | ablation | 20 / 11 / 24 | -0.0052 | 482.0 | 0.8852 | 1 | no significant diff |
| NACC_Auto | nacc_v2 | 26 / 5 / 24 | -0.0192 | 606.0 | 0.7667 | 1 | no significant diff |

### 6.3 unknown_k — All 60 Datasets (ITC, `n = 60`)

| Comparator | Family | W / T / L | Mean dARI | Wilcoxon W | p_raw | p_holm | Verdict (a=0.05) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hdbscan | baseline_v3 | 52 / 3 / 5 | +0.3149 | 51.0 | 7.201e-10 | 8.641e-09 | specdual_ec BETTER |
| cohirf | baseline_v3 | 53 / 0 / 7 | +0.3162 | 101.0 | 2.068e-09 | 2.275e-08 | specdual_ec BETTER |
| gmm | baseline_v3 | 47 / 1 / 12 | +0.1961 | 307.0 | 1.284e-05 | 0.0001284 | specdual_ec BETTER |
| sc3_bulk | baseline_v3 | 43 / 1 / 16 | +0.1938 | 315.0 | 1.69e-05 | 0.0001521 | specdual_ec BETTER |
| agglomerative | baseline_v3 | 41 / 1 / 18 | +0.1133 | 451.0 | 0.001054 | 0.008428 | specdual_ec BETTER |
| monti_cc | baseline_v3 | 38 / 1 / 21 | +0.1535 | 483.0 | 0.002411 | 0.01688 | specdual_ec BETTER |
| specdual_euconly | ablation | 33 / 8 / 19 | +0.0597 | 423.0 | 0.01542 | 0.0925 | no significant diff |
| kmeans | baseline_v3 | 37 / 1 / 22 | +0.1251 | 574.0 | 0.0189 | 0.09452 | no significant diff |
| spectral | baseline_v3 | 37 / 1 / 22 | +0.0792 | 609.0 | 0.03723 | 0.1489 | no significant diff |
| safe_hc | baseline_v3 | 30 / 4 / 26 | +0.0572 | 711.0 | 0.4779 | 1 | no significant diff |
| specdual_noscreen | ablation | 30 / 7 / 23 | +0.0151 | 671.0 | 0.6936 | 1 | no significant diff |
| specdual_uniform | ablation | 21 / 10 / 29 | +0.0059 | 544.0 | 0.3725 | 1 | no significant diff |

### 6.4 unknown_k — Non-Large-$N$ Feasible Cohorts (`n < 10,000`, `n = 55`)

| Comparator | Family | W / T / L | Mean dARI | Wilcoxon W | p_raw | p_holm | Verdict (a=0.05) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hdbscan | baseline_v3 | 47 / 3 / 5 | +0.3239 | 45.0 | 4.492e-09 | 5.39e-08 | specdual_ec BETTER |
| cohirf | baseline_v3 | 48 / 0 / 7 | +0.3347 | 91.0 | 1.278e-08 | 1.405e-07 | specdual_ec BETTER |
| sc3_bulk | baseline_v3 | 41 / 1 / 13 | +0.2180 | 215.0 | 5.575e-06 | 5.575e-05 | specdual_ec BETTER |
| gmm | baseline_v3 | 44 / 1 / 10 | +0.2190 | 218.0 | 6.3e-06 | 5.67e-05 | specdual_ec BETTER |
| agglomerative | baseline_v3 | 39 / 1 / 15 | +0.1290 | 325.0 | 0.0003247 | 0.002597 | specdual_ec BETTER |
| monti_cc | baseline_v3 | 37 / 1 / 17 | +0.1667 | 358.0 | 0.0009309 | 0.006516 | specdual_ec BETTER |
| kmeans | baseline_v3 | 36 / 1 / 18 | +0.1457 | 400.0 | 0.003188 | 0.01913 | specdual_ec BETTER |
| spectral | baseline_v3 | 34 / 1 / 20 | +0.0889 | 490.0 | 0.0297 | 0.1272 | no significant diff |
| specdual_euconly | ablation | 29 / 7 / 19 | +0.0627 | 371.0 | 0.02544 | 0.1272 | no significant diff |
| safe_hc | baseline_v3 | 28 / 4 / 23 | +0.0659 | 565.0 | 0.3583 | 1 | no significant diff |
| specdual_noscreen | ablation | 28 / 6 / 21 | +0.0186 | 561.0 | 0.6149 | 1 | no significant diff |
| specdual_uniform | ablation | 19 / 9 / 27 | +0.0097 | 477.0 | 0.4948 | 1 | no significant diff |

## 7. Full Per-Dataset ARI Breakdown (All 60 Datasets)

*Note: `†` indicates $O(n)$ Landmark out-of-sample wrapper (`m = 1,500`, `used_landmark_wrapper=True`) applied strictly for $n > 3{{,}}000$ (`thyroid_ann`, `har`, `dry_bean`, `cifar10`, `covertype`, `unsw_nb15`; plus `NACC_Scalable` for $n > 15{{,}}000$). All $n \le 3{{,}}000$ cohorts and native $O(n)$ baselines (`kmeans`, `gmm`, `cohirf`, `hdbscan`) ran on full $N$. Tags: `MEM` = RAM limit, `TMO` = timeout, `NOISE` = `hdbscan` all-noise (`ARI = 0.000` ITC).*

### 7.1 Per-Dataset Mean ARI — `fixed_k`

| dataset | subgroup | n | p | K | specdual_uniform | specdual_noscreen | specdual_ec | NACC_Auto | safe_hc | NACC_Scalable | gmm | NACC_V6_filter | monti_cc | NACC_V6_hybrid | sc3_bulk | spectral | specdual_euconly | kmeans | agglomerative | cohirf | hdbscan |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `wine` | clinical_uci_tabular | 178 | 13 | 3 | 0.827 | 0.862 | 0.845 | 0.783 | 0.897 | 0.784 | 0.915 | 0.666 | 0.897 | 0.757 | 0.737 | 0.880 | 0.738 | 0.897 | 0.790 | 0.481 | 0.433 |
| `parkinsons` | clinical_uci_tabular | 195 | 22 | 2 | 0.150 | 0.132 | 0.139 | -0.096 | 0.143 | -0.090 | 0.108 | -0.089 | -0.090 | -0.096 | 0.126 | 0.153 | 0.137 | -0.096 | 0.127 | -0.058 | NOISE |
| `lung_gse31210` | clinical_uci_tabular | 226 | 23 | 2 | 0.005 | -0.001 | 0.005 | 0.005 | 0.007 | 0.005 | 0.095 | 0.005 | 0.162 | 0.005 | 0.057 | 0.008 | 0.005 | 0.162 | 0.023 | 0.072 | 0.005 |
| `ecoli` | clinical_uci_tabular | 336 | 7 | 8 | 0.456 | 0.425 | 0.455 | 0.378 | 0.420 | 0.391 | 0.532 | 0.433 | 0.503 | 0.440 | 0.311 | 0.382 | 0.407 | 0.509 | 0.518 | 0.586 | 0.402 |
| `ionosphere` | clinical_uci_tabular | 351 | 33 | 2 | 0.058 | -0.002 | -0.018 | 0.204 | 0.129 | 0.204 | 0.224 | 0.212 | 0.168 | 0.183 | 0.097 | -0.034 | 0.048 | 0.168 | 0.177 | 0.135 | -0.018 |
| `dermatology` | clinical_uci_tabular | 366 | 34 | 6 | 0.842 | 0.927 | 0.909 | 0.698 | 0.864 | 0.705 | 0.787 | 0.664 | 0.749 | 0.753 | 0.925 | 0.935 | 0.680 | 0.701 | 0.902 | 0.652 | 0.283 |
| `arrhythmia` | clinical_uci_tabular | 452 | 262 | 13 | 0.030 | 0.035 | 0.036 | 0.075 | 0.084 | 0.041 | 0.129 | 0.082 | 0.118 | 0.143 | -0.072 | 0.036 | 0.033 | 0.092 | 0.027 | 0.088 | NOISE |
| `breast_cancer_wdbc` | clinical_uci_tabular | 569 | 30 | 2 | 0.396 | 0.543 | 0.440 | 0.678 | 0.711 | 0.672 | 0.678 | 0.487 | 0.671 | 0.677 | 0.240 | 0.761 | 0.406 | 0.659 | 0.575 | -0.006 | NOISE |
| `qsar_biodeg` | clinical_uci_tabular | 1055 | 41 | 2 | -0.039 | 0.036 | -0.039 | -0.050 | 0.121 | 0.022 | -0.039 | -0.054 | 0.045 | -0.045 | 0.143 | -0.027 | -0.039 | 0.050 | 0.216 | -0.001 | -0.049 |
| `mice_protein` | clinical_uci_tabular | 1080 | 83 | 8 | 0.778 | 0.322 | 0.778 | 0.569 | 0.304 | 0.511 | 0.232 | 0.998 | 0.195 | 0.614 | 0.138 | 0.299 | 0.634 | 0.166 | 0.246 | 0.258 | 0.347 |
| `digits_10c` | clinical_uci_tabular | 1797 | 64 | 10 | 0.693 | 0.697 | 0.691 | 0.458 | 0.670 | 0.436 | 0.379 | 0.352 | 0.538 | 0.445 | 0.563 | 0.707 | 0.687 | 0.500 | 0.664 | 0.296 | 0.611 |
| `thyroid_ann` | clinical_uci_tabular | 3772 | 21 | 3 | -0.040† | -0.032† | -0.042† | -0.025† | -0.035† | -0.004 | 0.131 | -0.031† | -0.065† | -0.026† | 0.023† | -0.017† | -0.040† | -0.073 | -0.035† | -0.017 | -0.013 |
| `bladderbatch` | high_d_omics | 57 | 22283 | 3 | 0.357 | 0.296 | 0.325 | 0.345 | 0.402 | 0.368 | 0.443 | 0.325 | 0.290 | 0.326 | 0.179 | 0.366 | 0.261 | 0.424 | 0.465 | 0.345 | 0.252 |
| `cns_pomeroy` | high_d_omics | 60 | 7129 | 2 | 0.005 | -0.002 | -0.005 | -0.016 | -0.009 | -0.028 | -0.040 | -0.000 | -0.006 | -0.015 | -0.001 | -0.004 | -0.014 | -0.004 | -0.022 | -0.010 | NOISE |
| `colon_alon` | high_d_omics | 62 | 2000 | 2 | -0.017 | -0.018 | -0.017 | -0.009 | -0.009 | -0.011 | -0.017 | -0.017 | -0.011 | -0.012 | -0.016 | -0.023 | -0.020 | -0.020 | -0.016 | -0.018 | 0.132 |
| `lymphoma3_alizadeh` | high_d_omics | 66 | 4026 | 3 | 0.918 | 0.950 | 0.918 | 0.712 | 0.660 | 0.689 | 0.559 | 0.852 | 0.395 | 0.767 | 0.400 | 0.855 | 0.873 | 0.387 | 0.751 | -0.042 | 0.539 |
| `leukemia_golub` | high_d_omics | 72 | 7129 | 2 | 0.240 | 0.162 | 0.258 | 0.302 | 0.148 | 0.380 | 0.197 | 0.254 | 0.178 | 0.240 | 0.162 | 0.139 | 0.175 | 0.162 | 0.082 | -0.024 | -0.054 |
| `mll_armstrong` | high_d_omics | 72 | 12582 | 3 | 0.500 | 0.465 | 0.528 | 0.594 | 0.402 | 0.711 | 0.503 | 0.514 | 0.365 | 0.480 | 0.433 | 0.383 | 0.378 | 0.289 | 0.491 | 0.000 | 0.131 |
| `dlbcl_shipp` | high_d_omics | 77 | 5469 | 2 | -0.013 | 0.072 | -0.052 | -0.096 | 0.052 | -0.089 | 0.016 | -0.095 | 0.052 | -0.081 | 0.131 | 0.060 | -0.095 | 0.025 | 0.052 | 0.052 | -0.090 |
| `srbct_khan` | high_d_omics | 83 | 2308 | 4 | 0.160 | 0.057 | 0.211 | 0.470 | 0.036 | 0.459 | 0.119 | 0.431 | 0.033 | 0.553 | 0.034 | 0.080 | 0.252 | 0.042 | 0.109 | 0.072 | 0.281 |
| `gli` | high_d_omics | 85 | 22283 | 2 | 0.079 | 0.153 | 0.131 | -0.001 | 0.174 | -0.003 | 0.139 | -0.054 | 0.140 | -0.053 | 0.104 | 0.201 | 0.175 | 0.127 | 0.180 | 0.053 | 0.118 |
| `lymphoma9` | high_d_omics | 96 | 4026 | 9 | 0.303 | 0.366 | 0.303 | 0.521 | 0.363 | 0.385 | 0.404 | 0.484 | 0.498 | 0.455 | 0.325 | 0.342 | 0.331 | 0.468 | 0.346 | 0.216 | NOISE |
| `breast_vantveer` | high_d_omics | 97 | 24188 | 2 | 0.040 | 0.029 | 0.034 | 0.026 | 0.002 | 0.005 | 0.003 | 0.005 | 0.002 | 0.005 | 0.031 | 0.006 | 0.029 | 0.002 | 0.002 | 0.002 | NOISE |
| `prostate_singh` | high_d_omics | 102 | 12600 | 2 | 0.012 | 0.016 | 0.016 | 0.248 | 0.008 | 0.033 | 0.030 | 0.028 | 0.049 | 0.024 | 0.015 | -0.003 | 0.026 | 0.049 | 0.026 | 0.001 | NOISE |
| `mol_promoters` | high_d_omics | 106 | 228 | 2 | 0.043 | 0.063 | 0.102 | 0.069 | 0.048 | 0.112 | 0.026 | 0.035 | 0.171 | 0.043 | 0.249 | 0.045 | 0.047 | 0.287 | 0.043 | 0.024 | NOISE |
| `breast_chin` | high_d_omics | 118 | 22215 | 2 | 0.152 | 0.300 | 0.148 | 0.537 | 0.005 | 0.547 | 0.020 | 0.572 | 0.020 | 0.573 | -0.010 | 0.421 | 0.141 | 0.020 | -0.008 | -0.001 | NOISE |
| `chemo_taxane` | high_d_omics | 159 | 61359 | 2 | -0.013 | -0.009 | -0.011 | 0.002 | -0.008 | 0.002 | -0.005 | 0.004 | -0.005 | 0.003 | -0.005 | -0.012 | -0.012 | -0.006 | -0.014 | -0.000 | NOISE |
| `lung_gordon` | high_d_omics | 181 | 12533 | 2 | 0.841 | 0.973 | 0.851 | 0.899 | 0.591 | 0.918 | 0.210 | 0.908 | 0.391 | 0.927 | 0.023 | 0.600 | 0.630 | 0.264 | 0.391 | -0.009 | NOISE |
| `smk` | high_d_omics | 187 | 19993 | 2 | 0.064 | 0.073 | 0.062 | 0.003 | 0.062 | 0.003 | 0.019 | 0.002 | -0.001 | 0.002 | 0.034 | 0.075 | 0.064 | 0.004 | -0.004 | 0.001 | 0.102 |
| `gcm_ramaswamy` | high_d_omics | 190 | 16063 | 14 | 0.336 | 0.358 | 0.340 | 0.082 | 0.188 | 0.155 | 0.148 | 0.075 | 0.130 | 0.054 | 0.370 | 0.233 | 0.218 | 0.127 | 0.141 | 0.055 | NOISE |
| `ap_prostate_lung` | high_d_omics | 195 | 10935 | 2 | 0.912 | 0.854 | 0.879 | 0.919 | 0.822 | 0.919 | 0.841 | 0.919 | 0.841 | 0.919 | 0.879 | 0.841 | 0.879 | 0.841 | 0.899 | 0.151 | NOISE |
| `arcene` | high_d_omics | 200 | 9961 | 2 | 0.061 | 0.073 | 0.061 | 0.030 | 0.073 | 0.054 | 0.027 | 0.047 | 0.085 | 0.050 | 0.089 | 0.061 | 0.061 | 0.085 | 0.098 | -0.001 | 0.092 |
| `lung_bhattacharjee` | high_d_omics | 203 | 12600 | 5 | 0.368 | 0.340 | 0.370 | 0.594 | 0.089 | 0.553 | 0.173 | 0.547 | 0.146 | 0.494 | 0.189 | 0.243 | 0.399 | 0.164 | 0.082 | 0.223 | NOISE |
| `ovarian` | high_d_omics | 253 | 15154 | 2 | 0.023 | 0.017 | 0.008 | -0.030 | -0.004 | -0.028 | 0.002 | -0.009 | 0.010 | -0.029 | 0.004 | 0.018 | -0.003 | 0.009 | 0.011 | 0.026 | NOISE |
| `ap_prostate_ovary` | high_d_omics | 267 | 10935 | 2 | 0.958 | 0.968 | 0.953 | 0.953 | 0.937 | 0.953 | 0.968 | 0.947 | 0.943 | 0.958 | 0.968 | 0.922 | 0.958 | 0.963 | 0.937 | -0.011 | NOISE |
| `ap_ovary_lung` | high_d_omics | 324 | 10935 | 2 | 0.652 | 0.662 | 0.655 | 0.618 | 0.390 | 0.634 | 0.446 | 0.627 | 0.496 | 0.588 | 0.465 | 0.584 | 0.548 | 0.493 | 0.341 | -0.002 | NOISE |
| `ap_lung_kidney` | high_d_omics | 386 | 10935 | 2 | 0.246 | 0.566 | 0.256 | 0.756 | 0.832 | 0.762 | 0.807 | 0.752 | 0.810 | 0.743 | 0.532 | -0.037 | -0.041 | 0.807 | 0.800 | -0.004 | NOISE |
| `ap_colon_lung` | high_d_omics | 412 | 10935 | 2 | 0.646 | 0.581 | 0.636 | 0.674 | 0.600 | 0.701 | 0.586 | 0.656 | 0.500 | 0.684 | 0.413 | 0.573 | 0.635 | 0.496 | 0.459 | 0.015 | NOISE |
| `ap_breast_prostate` | high_d_omics | 413 | 10935 | 2 | 0.960 | 0.956 | 0.964 | 0.952 | 0.952 | 0.960 | 0.327 | 0.952 | -0.031 | 0.947 | 0.952 | 0.964 | 0.952 | 0.634 | 0.964 | -0.001 | 0.916 |
| `ap_ovary_kidney` | high_d_omics | 458 | 10935 | 2 | 0.892 | 0.293 | 0.600 | 0.742 | 0.881 | 0.809 | 0.847 | 0.757 | 0.881 | 0.735 | 0.681 | -0.012 | -0.013 | 0.881 | 0.833 | 0.001 | NOISE |
| `ap_breast_kidney` | high_d_omics | 604 | 10935 | 2 | 0.886 | 0.868 | 0.882 | 0.697 | 0.865 | 0.675 | 0.884 | 0.703 | 0.823 | 0.700 | 0.823 | 0.021 | 0.884 | 0.829 | 0.847 | 0.002 | 0.823 |
| `tcga_pancan_uci401` | high_d_omics | 801 | 20264 | 5 | 0.996 | 0.994 | 0.996 | 0.981 | 0.970 | 0.839 | 0.791 | 0.985 | 0.815 | 0.984 | 0.681 | 0.986 | 0.992 | 0.800 | 0.775 | 0.156 | 0.671 |
| `har` | large_n | 10299 | 561 | 6 | 0.457† | 0.451† | 0.467† | 0.273† | 0.449† | 0.337 | 0.260 | 0.366† | 0.364† | 0.363† | 0.323† | 0.446† | 0.426† | 0.420 | 0.384† | 0.321 | 0.319 |
| `dry_bean` | large_n | 13611 | 16 | 7 | 0.587† | 0.702† | 0.602† | 0.669† | 0.682† | 0.559 | 0.636 | 0.551† | 0.678† | 0.568† | 0.526† | 0.669† | 0.643† | 0.669 | 0.653† | 0.301 | 0.033 |
| `cifar10` | large_n | 60000 | 384 | 10 | 0.779† | 0.790† | 0.770† | 0.831† | 0.823† | 0.792† | 0.745 | 0.764† | 0.787† | 0.775† | 0.776† | 0.773† | 0.742† | 0.849 | 0.754† | 0.684 | TMO |
| `covertype` | large_n | 581012 | 54 | 7 | 0.074† | 0.076† | 0.068† | 0.050† | 0.087† | 0.061† | 0.085 | 0.039† | 0.089† | 0.048† | 0.044† | 0.061† | 0.081† | 0.064 | 0.114† | 0.008 | TMO |
| `unsw_nb15` | large_n | 2280090 | 43 | 2 | 0.039† | -0.012† | 0.275† | 0.047† | 0.392† | 0.287† | 0.054 | 0.452† | 0.394† | 0.046† | 0.093† | -0.026† | -0.023† | 0.396 | 0.405† | 0.000 | TMO |
| `synth_sparse_highdim` | synthetic | 180 | 500 | 4 | 1.000 | 0.940 | 1.000 | 1.000 | 0.078 | 0.092 | 0.013 | 0.178 | -0.002 | 0.054 | 0.879 | 0.026 | 0.181 | 0.002 | 0.059 | 0.024 | NOISE |
| `synth_highdim_tnoise` | synthetic | 200 | 600 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.495 | 0.048 | -0.002 | 0.485 | 0.004 | 0.253 | 0.778 | 0.107 | 0.519 | 0.003 | 0.015 | 0.067 | NOISE |
| `synth_v3_nonlinear` | synthetic | 200 | 120 | 3 | 0.078 | 0.028 | 0.073 | 0.171 | 0.129 | 0.165 | 0.436 | 0.155 | 0.113 | 0.111 | 0.101 | 0.069 | 0.129 | 0.067 | 0.095 | 0.040 | NOISE |
| `synth_imbalanced_omics` | synthetic | 205 | 400 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.924 | 1.000 | 0.961 | 1.000 | 1.000 | 1.000 | 1.000 | 0.877 | 0.983 | 0.842 | NOISE |
| `synth_hetero_reliability` | synthetic | 210 | 200 | 3 | 0.908 | 0.917 | 0.912 | 0.887 | 0.917 | 0.891 | 0.990 | 0.618 | 0.917 | 0.904 | 0.917 | 0.866 | 0.804 | 0.922 | 0.879 | 0.787 | NOISE |
| `synth_nonlinear_manifold` | synthetic | 210 | 250 | 3 | 0.189 | 0.163 | 0.144 | 0.154 | 0.158 | 0.179 | 0.285 | 0.153 | 0.224 | 0.143 | 0.232 | 0.111 | 0.144 | 0.181 | 0.134 | 0.093 | NOISE |
| `synth_v3_heavytail` | synthetic | 210 | 700 | 3 | 0.948 | 1.000 | 0.986 | 0.586 | 1.000 | 0.192 | 0.095 | 0.158 | 0.000 | 0.174 | 1.000 | 0.108 | 0.638 | 0.265 | 0.214 | 0.001 | NOISE |
| `synth_v3_sparse` | synthetic | 220 | 1200 | 4 | 0.937 | 0.939 | 0.940 | 0.170 | 0.917 | 0.165 | 0.080 | 0.222 | 0.121 | 0.088 | 0.928 | 0.392 | 0.924 | 0.104 | 0.379 | 0.019 | NOISE |
| `synth_batch_shift` | synthetic | 240 | 300 | 3 | 0.162 | 0.156 | 0.162 | 1.000 | 0.196 | 0.158 | 0.196 | 0.173 | 0.162 | 0.156 | 0.162 | 0.146 | 0.162 | 0.162 | 0.162 | 0.210 | 0.006 |
| `synth_block_batch` | synthetic | 240 | 300 | 3 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.068 | 0.001 | 0.001 | 0.001 | 0.021 | 0.001 |
| `synth_multifactor_batch` | synthetic | 240 | 300 | 3 | 0.058 | 0.054 | 0.054 | 0.060 | 0.059 | 0.060 | 0.059 | 0.059 | 0.059 | 0.060 | 0.058 | 0.004 | 0.057 | 0.059 | 0.058 | 0.052 | 0.054 |
| `synth_nonlinear_batch` | synthetic | 240 | 300 | 3 | 0.465 | 0.466 | 0.347 | 1.000 | 0.206 | 0.214 | 0.197 | 0.208 | 0.214 | 0.214 | 0.295 | 1.000 | 1.000 | 0.214 | 0.214 | 0.229 | 0.569 |
| `synth_v3_imbalanced` | synthetic | 240 | 500 | 5 | 1.000 | 1.000 | 1.000 | 0.997 | 1.000 | 0.995 | 0.719 | 0.987 | 0.998 | 0.987 | 1.000 | 0.980 | 1.000 | 0.877 | 0.961 | 0.008 | NOISE |

### 7.2 Per-Dataset Mean ARI — `unknown_k`

| dataset | subgroup | n | p | K | specdual_uniform | specdual_ec | safe_hc | specdual_noscreen | specdual_euconly | spectral | agglomerative | kmeans | monti_cc | sc3_bulk | gmm | hdbscan | cohirf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `wine` | clinical_uci_tabular | 178 | 13 | 3 | 0.807 | 0.843 | 0.897 | 0.879 | 0.864 | 0.426 | 0.790 | 0.897 | 0.897 | 0.737 | 0.685 | 0.433 | 0.444 |
| `parkinsons` | clinical_uci_tabular | 195 | 22 | 2 | 0.122 | 0.112 | 0.093 | 0.129 | 0.137 | 0.048 | 0.100 | -0.096 | 0.058 | 0.063 | 0.051 | NOISE | 0.007 |
| `lung_gse31210` | clinical_uci_tabular | 226 | 23 | 2 | 0.021 | 0.005 | 0.026 | -0.002 | 0.005 | 0.028 | 0.023 | 0.162 | 0.073 | -0.001 | 0.020 | 0.005 | 0.128 |
| `ecoli` | clinical_uci_tabular | 336 | 7 | 8 | 0.711 | 0.689 | 0.701 | 0.726 | 0.581 | 0.382 | 0.710 | 0.697 | 0.677 | 0.291 | 0.571 | 0.402 | 0.004 |
| `ionosphere` | clinical_uci_tabular | 351 | 33 | 2 | 0.165 | 0.183 | 0.275 | -0.002 | 0.071 | 0.116 | 0.317 | 0.281 | 0.277 | 0.146 | 0.174 | -0.018 | 0.179 |
| `dermatology` | clinical_uci_tabular | 366 | 34 | 6 | 0.816 | 0.770 | 0.207 | 0.853 | 0.385 | 0.654 | 0.661 | 0.657 | 0.568 | 0.712 | 0.679 | 0.283 | 0.540 |
| `arrhythmia` | clinical_uci_tabular | 452 | 262 | 13 | 0.046 | 0.045 | 0.145 | 0.037 | 0.040 | 0.029 | 0.034 | 0.029 | 0.035 | -0.057 | 0.156 | NOISE | 0.040 |
| `breast_cancer_wdbc` | clinical_uci_tabular | 569 | 30 | 2 | 0.456 | 0.432 | 0.713 | 0.729 | 0.538 | 0.761 | 0.575 | 0.659 | 0.536 | 0.150 | 0.160 | NOISE | 0.611 |
| `qsar_biodeg` | clinical_uci_tabular | 1055 | 41 | 2 | -0.039 | -0.038 | 0.057 | 0.036 | -0.039 | -0.002 | 0.052 | 0.071 | 0.133 | -0.007 | 0.046 | -0.049 | -0.001 |
| `mice_protein` | clinical_uci_tabular | 1080 | 83 | 8 | 0.852 | 0.661 | 0.296 | 0.001 | 0.251 | 0.207 | 0.200 | 0.026 | 0.143 | 0.149 | 0.244 | 0.347 | 0.262 |
| `digits_10c` | clinical_uci_tabular | 1797 | 64 | 10 | 0.692 | 0.669 | 0.532 | 0.696 | 0.686 | 0.696 | 0.664 | 0.500 | 0.224 | 0.563 | 0.379 | 0.611 | 0.000 |
| `thyroid_ann` | clinical_uci_tabular | 3772 | 21 | 3 | -0.019† | -0.019† | -0.031† | -0.018† | -0.008† | -0.029† | -0.020† | -0.040 | -0.066† | 0.023† | 0.038 | -0.013 | -0.011 |
| `bladderbatch` | high_d_omics | 57 | 22283 | 3 | 0.299 | 0.316 | 0.167 | 0.415 | 0.482 | 0.493 | 0.391 | 0.391 | 0.401 | 0.116 | 0.263 | 0.252 | 0.165 |
| `cns_pomeroy` | high_d_omics | 60 | 7129 | 2 | -0.021 | -0.019 | -0.005 | -0.016 | -0.011 | -0.004 | -0.022 | -0.025 | -0.030 | -0.005 | -0.024 | NOISE | -0.021 |
| `colon_alon` | high_d_omics | 62 | 2000 | 2 | 0.059 | 0.066 | 0.077 | 0.057 | 0.036 | 0.118 | 0.058 | 0.039 | 0.039 | 0.066 | -0.017 | 0.132 | 0.041 |
| `lymphoma3_alizadeh` | high_d_omics | 66 | 4026 | 3 | 0.402 | 0.846 | 0.259 | 0.663 | 0.846 | 0.866 | 0.751 | 0.828 | 0.536 | 0.176 | 0.528 | 0.539 | 0.183 |
| `leukemia_golub` | high_d_omics | 72 | 7129 | 2 | 0.145 | 0.123 | 0.157 | 0.142 | 0.158 | 0.139 | 0.082 | 0.162 | 0.058 | 0.111 | 0.072 | -0.054 | -0.010 |
| `mll_armstrong` | high_d_omics | 72 | 12582 | 3 | 0.553 | 0.536 | 0.525 | 0.520 | 0.508 | 0.508 | 0.508 | 0.447 | 0.410 | 0.258 | 0.421 | 0.131 | 0.484 |
| `dlbcl_shipp` | high_d_omics | 77 | 5469 | 2 | 0.068 | 0.089 | 0.021 | 0.029 | -0.095 | 0.060 | 0.052 | 0.028 | -0.027 | 0.044 | -0.004 | -0.090 | 0.052 |
| `srbct_khan` | high_d_omics | 83 | 2308 | 4 | 0.281 | 0.271 | 0.217 | 0.202 | 0.269 | 0.107 | 0.204 | 0.197 | 0.043 | 0.154 | 0.189 | 0.281 | 0.083 |
| `gli` | high_d_omics | 85 | 22283 | 2 | 0.108 | 0.119 | 0.069 | 0.108 | 0.090 | 0.201 | 0.180 | 0.123 | 0.204 | 0.056 | 0.071 | 0.118 | 0.019 |
| `lymphoma9` | high_d_omics | 96 | 4026 | 9 | 0.345 | 0.353 | 0.342 | 0.348 | 0.289 | 0.379 | 0.337 | 0.581 | 0.581 | 0.313 | 0.507 | NOISE | 0.149 |
| `breast_vantveer` | high_d_omics | 97 | 24188 | 2 | 0.046 | 0.046 | 0.020 | 0.034 | 0.031 | 0.006 | 0.002 | 0.002 | 0.059 | 0.024 | 0.038 | NOISE | 0.002 |
| `prostate_singh` | high_d_omics | 102 | 12600 | 2 | 0.018 | 0.016 | 0.098 | 0.014 | 0.021 | -0.003 | 0.026 | 0.049 | 0.022 | 0.045 | 0.004 | NOISE | 0.001 |
| `mol_promoters` | high_d_omics | 106 | 228 | 2 | 0.060 | 0.071 | 0.099 | 0.063 | 0.042 | 0.045 | 0.043 | 0.294 | 0.234 | 0.188 | 0.039 | NOISE | 0.128 |
| `breast_chin` | high_d_omics | 118 | 22215 | 2 | 0.360 | 0.331 | 0.248 | 0.304 | 0.337 | 0.315 | -0.008 | 0.020 | 0.309 | 0.069 | 0.208 | NOISE | 0.002 |
| `chemo_taxane` | high_d_omics | 159 | 61359 | 2 | 0.006 | 0.006 | 0.003 | 0.004 | 0.007 | 0.000 | -0.014 | -0.006 | -0.002 | 0.008 | -0.002 | NOISE | -0.006 |
| `lung_gordon` | high_d_omics | 181 | 12533 | 2 | 0.374 | 0.964 | 0.118 | 0.770 | 0.571 | 0.600 | 0.391 | 0.264 | 0.388 | 0.058 | 0.156 | NOISE | -0.009 |
| `smk` | high_d_omics | 187 | 19993 | 2 | 0.086 | 0.075 | 0.095 | 0.092 | 0.073 | 0.075 | -0.004 | 0.004 | 0.055 | 0.053 | 0.062 | 0.102 | -0.001 |
| `gcm_ramaswamy` | high_d_omics | 190 | 16063 | 14 | 0.052 | 0.054 | 0.229 | 0.311 | 0.029 | 0.103 | 0.047 | 0.056 | 0.082 | 0.333 | 0.241 | NOISE | -0.001 |
| `ap_prostate_lung` | high_d_omics | 195 | 10935 | 2 | 0.925 | 0.879 | 0.822 | 0.873 | 0.879 | 0.841 | 0.899 | 0.752 | 0.532 | 0.172 | 0.217 | NOISE | -0.028 |
| `arcene` | high_d_omics | 200 | 9961 | 2 | 0.077 | 0.092 | 0.092 | 0.092 | 0.092 | 0.061 | 0.098 | 0.085 | 0.092 | 0.056 | 0.049 | 0.092 | 0.005 |
| `lung_bhattacharjee` | high_d_omics | 203 | 12600 | 5 | 0.178 | 0.170 | 0.195 | 0.045 | 0.106 | 0.240 | 0.041 | 0.034 | 0.078 | 0.195 | 0.139 | NOISE | 0.179 |
| `ovarian` | high_d_omics | 253 | 15154 | 2 | 0.011 | 0.004 | 0.058 | 0.017 | 0.056 | 0.055 | 0.011 | 0.009 | 0.003 | 0.063 | 0.044 | NOISE | 0.007 |
| `ap_prostate_ovary` | high_d_omics | 267 | 10935 | 2 | 0.953 | 0.958 | 0.937 | 0.963 | 0.963 | 0.922 | 0.375 | 0.284 | 0.451 | 0.180 | 0.254 | NOISE | -0.018 |
| `ap_ovary_lung` | high_d_omics | 324 | 10935 | 2 | 0.254 | 0.252 | 0.342 | 0.258 | 0.412 | 0.584 | 0.271 | 0.493 | 0.367 | 0.182 | 0.182 | NOISE | -0.003 |
| `ap_lung_kidney` | high_d_omics | 386 | 10935 | 2 | 0.597 | 0.595 | 0.593 | 0.569 | 0.416 | 0.736 | 0.701 | 0.696 | 0.699 | 0.170 | 0.231 | NOISE | 0.007 |
| `ap_colon_lung` | high_d_omics | 412 | 10935 | 2 | 0.662 | 0.662 | 0.626 | 0.598 | 0.635 | 0.573 | 0.450 | 0.496 | 0.486 | 0.152 | 0.131 | NOISE | 0.020 |
| `ap_breast_prostate` | high_d_omics | 413 | 10935 | 2 | 0.964 | 0.964 | 0.952 | 0.956 | 0.956 | 0.964 | 0.964 | 0.250 | 0.377 | 0.183 | 0.094 | 0.916 | -0.069 |
| `ap_ovary_kidney` | high_d_omics | 458 | 10935 | 2 | 0.716 | 0.709 | 0.811 | 0.745 | 0.790 | 0.784 | 0.760 | 0.829 | 0.776 | 0.267 | 0.262 | NOISE | 0.005 |
| `ap_breast_kidney` | high_d_omics | 604 | 10935 | 2 | 0.852 | 0.849 | 0.865 | 0.840 | 0.846 | 0.842 | 0.806 | 0.787 | 0.575 | 0.256 | 0.218 | 0.823 | 0.001 |
| `tcga_pancan_uci401` | high_d_omics | 801 | 20264 | 5 | 0.889 | 0.958 | 0.847 | 0.924 | 0.852 | 0.689 | 0.815 | 0.787 | 0.489 | 0.372 | 0.583 | 0.671 | 0.018 |
| `har` | large_n | 10299 | 561 | 6 | 0.330† | 0.330† | 0.330† | 0.330† | 0.330† | 0.330† | 0.330† | 0.330 | 0.331† | 0.383† | 0.326 | 0.319 | 0.296 |
| `dry_bean` | large_n | 13611 | 16 | 7 | 0.273† | 0.156† | 0.596† | 0.278† | 0.033† | 0.447† | 0.307† | 0.299 | 0.443† | 0.540† | 0.569 | 0.033 | 0.007 |
| `cifar10` | large_n | 60000 | 384 | 10 | 0.778† | 0.785† | 0.456† | 0.778† | 0.774† | 0.656† | 0.754† | 0.849 | 0.299† | 0.776† | 0.745 | TMO | 0.564 |
| `covertype` | large_n | 581012 | 54 | 7 | 0.008† | 0.018† | 0.087† | 0.018† | 0.018† | 0.069† | -0.000† | 0.087 | 0.042† | 0.038† | 0.065 | TMO | 0.001 |
| `unsw_nb15` | large_n | 2280090 | 43 | 2 | 0.223† | 0.142† | 0.157† | 0.146† | 0.138† | 0.069† | 0.336† | 0.374 | 0.270† | 0.058† | TMO | TMO | 0.000 |
| `synth_sparse_highdim` | synthetic | 180 | 500 | 4 | 0.971 | 0.970 | 0.128 | 1.000 | 0.168 | 0.026 | 0.020 | -0.006 | -0.003 | 0.137 | -0.003 | NOISE | 0.002 |
| `synth_highdim_tnoise` | synthetic | 200 | 600 | 4 | 1.000 | 1.000 | 0.405 | 0.967 | 0.517 | 0.449 | 0.012 | 0.001 | -0.003 | 0.503 | 0.008 | NOISE | 0.000 |
| `synth_v3_nonlinear` | synthetic | 200 | 120 | 3 | 0.406 | 0.435 | 0.098 | 0.023 | 0.440 | 0.092 | 0.120 | 0.100 | 0.083 | 0.158 | 0.532 | NOISE | 0.057 |
| `synth_imbalanced_omics` | synthetic | 205 | 400 | 4 | 1.000 | 1.000 | 0.969 | 1.000 | 1.000 | 0.902 | 0.983 | 0.938 | 0.908 | 0.665 | 0.698 | NOISE | 0.760 |
| `synth_hetero_reliability` | synthetic | 210 | 200 | 3 | 0.908 | 0.908 | 0.569 | 0.922 | 0.768 | 0.562 | 0.879 | 0.922 | 0.904 | 0.304 | 0.569 | NOISE | 0.725 |
| `synth_nonlinear_manifold` | synthetic | 210 | 250 | 3 | 0.107 | 0.102 | 0.299 | 0.095 | 0.144 | 0.061 | 0.078 | 0.097 | 0.240 | 0.242 | 0.285 | NOISE | 0.092 |
| `synth_v3_heavytail` | synthetic | 210 | 700 | 3 | 0.913 | 0.948 | 0.969 | 1.000 | 0.681 | 0.145 | 0.142 | 0.122 | 0.000 | 0.341 | 0.092 | NOISE | 0.006 |
| `synth_v3_sparse` | synthetic | 220 | 1200 | 4 | 0.932 | 0.932 | 0.724 | 0.928 | 0.701 | 0.268 | 0.379 | 0.055 | 0.026 | 0.385 | 0.037 | NOISE | 0.017 |
| `synth_batch_shift` | synthetic | 240 | 300 | 3 | 0.574 | 0.574 | 0.574 | 0.574 | 0.574 | 0.465 | 0.006 | 0.006 | 0.162 | 0.411 | 0.508 | 0.006 | 0.006 |
| `synth_block_batch` | synthetic | 240 | 300 | 3 | 0.401 | 0.135 | 0.356 | 0.173 | 0.001 | 0.340 | 0.001 | 0.001 | 0.001 | 0.375 | 0.173 | 0.001 | -0.004 |
| `synth_multifactor_batch` | synthetic | 240 | 300 | 3 | 0.066 | 0.054 | 0.255 | 0.054 | 0.077 | 0.291 | 0.054 | 0.054 | 0.058 | 0.318 | 0.054 | 0.054 | 0.041 |
| `synth_nonlinear_batch` | synthetic | 240 | 300 | 3 | 0.593 | 0.593 | 0.593 | 0.593 | 0.642 | 0.569 | 0.305 | 0.305 | 0.214 | 0.441 | 0.517 | 0.569 | 0.239 |
| `synth_v3_imbalanced` | synthetic | 240 | 500 | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.675 | 0.961 | 0.945 | 0.762 | 1.000 | 0.480 | NOISE | 0.417 |
