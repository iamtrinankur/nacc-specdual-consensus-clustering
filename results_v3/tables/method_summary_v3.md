# Phase 6 Held-Out Method Summary (`results_v3/tables/method_summary_v3.md`)

**Caption:** Prospective comparison across `19` brand-new held-out biomedical/molecular and synthetic cohorts (`10` seeds `42..51` per dataset; `190` planned runs per method per K-regime). Under the intent-to-cluster (ITC) convention, uncompleted runs (including HDBSCAN all-noise outputs where `noise_frac = 1.0`, `130/190` runs across 13 datasets) receive `ARI = 0`, `NMI = 0`, and pairwise seed-stability `ARI = 0`. `ari_itc_mean`, `nmi_itc_mean`, `stab_ari_pairwise_itc`, and `silhouette_input_mean` are computed as per-dataset means first, then averaged across datasets so every dataset carries equal weight (`n = 19` primary unit). `runtime_sec_median` and `peak_memory_mb_median` report medians across completed runs (`peak_mem_mb` measured via `tracemalloc` at seed 42). Within each block, rows are sorted by `ari_itc_mean` (highest first); best values per column are **bolded** (lowest for runtime and memory); incomplete methods (`completion_rate < 1.0`) are tagged `(incomp.)`.

## Fixed-K (Oracle K Given)

| Method | Completion | ARI (ITC) | NMI (ITC) | Pairwise Stab. (ITC) | Silhouette (Input) | Runtime (s, med) | Peak Mem (MB, med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `specdual_uniform` | **1.0000** | **0.5676** | **0.5896** | 0.8694 | 0.0861 | 2.25 | 93.13 |
| `specdual_ec` | **1.0000** | 0.5634 | 0.5835 | 0.8819 | 0.0889 | 2.38 | 93.13 |
| `safe_hc` | **1.0000** | 0.5549 | 0.5697 | 0.9025 | 0.0825 | 2.82 | 48.76 |
| `specdual_noscreen` | **1.0000** | 0.5210 | 0.5472 | 0.8535 | 0.0902 | 1.98 | 93.13 |
| `sc3_bulk` | **1.0000** | 0.5183 | 0.5375 | 0.8168 | 0.0716 | 3.82 | 98.87 |
| `agglomerative` | **1.0000** | 0.4794 | 0.4882 | **1.0000** | 0.0886 | **0.06** | 5.13 |
| `specdual_euconly` | **1.0000** | 0.4712 | 0.4990 | 0.8582 | 0.0951 | 1.86 | 67.09 |
| `kmeans` | **1.0000** | 0.4706 | 0.4719 | 0.7476 | 0.1041 | 0.26 | 5.99 |
| `monti_cc` | **1.0000** | 0.4558 | 0.4597 | 0.7485 | 0.1095 | 1.64 | 55.92 |
| `gmm` | **1.0000** | 0.4499 | 0.4666 | 0.6871 | 0.1028 | 0.22 | 7.67 |
| `spectral` | **1.0000** | 0.3391 | 0.3749 | 0.9943 | 0.0962 | 0.12 | 2.97 |
| `hdbscan` (incomp.) | 0.3158 | 0.1286 | 0.1441 | 0.3158 | 0.1437 | 0.16 | **0.78** |
| `cohirf` | **1.0000** | 0.0857 | 0.1260 | 0.3263 | **0.2229** | 0.53 | 7.60 |

## Unknown-K (Label-Free Estimated K)

| Method | Completion | ARI (ITC) | NMI (ITC) | Pairwise Stab. (ITC) | Silhouette (Input) | Runtime (s, med) | Peak Mem (MB, med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `specdual_uniform` | **1.0000** | **0.5812** | **0.5995** | 0.8594 | 0.0907 | 3.82 | 93.13 |
| `specdual_ec` | **1.0000** | 0.5695 | 0.5893 | 0.8749 | 0.0917 | 4.64 | 93.13 |
| `safe_hc` | **1.0000** | 0.5335 | 0.5492 | 0.8613 | 0.0889 | 18.52 | 51.49 |
| `specdual_noscreen` | **1.0000** | 0.5233 | 0.5318 | 0.9200 | 0.1028 | 4.34 | 93.13 |
| `specdual_euconly` | **1.0000** | 0.5095 | 0.5299 | 0.7987 | 0.0982 | 2.75 | 67.09 |
| `spectral` | **1.0000** | 0.4457 | 0.4480 | 0.9930 | 0.0828 | 0.29 | 34.37 |
| `agglomerative` | **1.0000** | 0.4305 | 0.4412 | **1.0000** | 0.1081 | 1.18 | 17.02 |
| `kmeans` | **1.0000** | 0.3928 | 0.3948 | 0.7399 | 0.1210 | 2.10 | 17.83 |
| `monti_cc` | **1.0000** | 0.3593 | 0.3816 | 0.6815 | 0.1075 | 10.75 | 59.19 |
| `sc3_bulk` | **1.0000** | 0.2340 | 0.3654 | 0.5749 | 0.0000 | 4.06 | 98.87 |
| `gmm` | **1.0000** | 0.2224 | 0.3351 | 0.5387 | 0.0547 | 2.34 | 8.97 |
| `hdbscan` (incomp.) | 0.3158 | 0.1286 | 0.1441 | 0.3158 | 0.1437 | **0.13** | **0.77** |
| `cohirf` | **1.0000** | 0.0706 | 0.1091 | 0.4054 | **0.2351** | 0.76 | 7.04 |

