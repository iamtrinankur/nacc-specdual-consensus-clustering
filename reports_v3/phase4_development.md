# Phase 4 Report: Implementation, Unlabeled Tuning, Ablations & Development Screening (`reports_v3/phase4_development.md`)

**Date:** 2026-12-05  
**Implementation:** `src/newalgo/specdual_ec.py` (with unit tests in `tests/test_newalgo_v3.py`)  
**Benchmark Script:** `experiments_v3/run_phase4_dev.py`  
**Saved Results:** `results_v3/aggregated/phase4_tuning_summary.csv`, `results_v3/aggregated/phase4_dev_leaderboard_oracle.csv`, `results_v3/aggregated/phase4_dev_leaderboard_estk.csv`, `results_v3/aggregated/dev_perturbation_summary.csv`, `results_v3/aggregated/phase4_summary.json`

---

## 1. Implementation & Stop-Rule Redesign History (Transparent Audit)

Following Phase 3 (`reports_v3/phase3_design.md`), `SpecDualEC` (`specdual_ec`) and its three matched ablations (`specdual_noscreen`, `specdual_uniform`, `specdual_euconly`) were implemented in `src/newalgo/specdual_ec.py` under the `ClusteringMethod` interface.

### 1.1 Initial Draft Result & Triggered Redesign (Max 1 Permitted Pre-Freeze Revision)
- **Initial Draft (`v1`) Failure on Dev:** Initial development evaluation scored `0.2308` Oracle ARI (`n = 23` dev datasets), falling **below the median Phase 2 baseline** (`gmm = 0.2453`). Controlled inspection showed that `21 / 23` datasets matched or beat `sc3_bulk`, while two synthetic datasets (`synth_sparse_highdim`: `0.0131` vs `0.9332`, `synth_highdim_tnoise`: `0.0102` vs `0.8397`) accounted for the entire shortfall.
- **Root Cause Identified:** In high-dimensional sparse/heavy-tail distance matrices, peripheral noise dominates the leading `1..k` PCA & Laplacian dimensions (`d=4` gave `~0.00` ARI), whereas normalized global Graph Laplacian modes across bandwidths `d_mid = max(k+3, 0.05*n)` to `d_hi = max(d_mid+2, min(16, 0.08*n))` recovered `1.000` ARI. In `v1`, `PCA` noise views (9/18 views) outvoted the `3` sparse Laplacian views, and strict Frobenius error `w_m` suppressed minority high-accuracy views.
- **Single Authorized Redesign (`v2`):** Removed noisy global `PCA` KMeans views from majority voting, implemented the **dual-scale spectral bank** (Global RBF Laplacians at `[d_mid, d_hi]` + Self-Tuning Mutual-kNN Laplacians at `[k, k+2]` + 2 compact PCA-Ward views), added a `0.30 / M` uniform floor to `w_m` (`w = 0.70*softmax + 0.30/M`) so strong metric views cannot be silenced, and switched `estK` to cached fixed-geometry Silhouette + consensus crispness.

---

## 2. Unlabeled Hyperparameter Tuning (`6` Configs, Zero Ground-Truth Labels)

All 6 preregistered configurations (`C0..C5`) were evaluated on the 23 dev datasets (`seeds 42..44`) using strictly **label-free** internal metrics: `unlabeled_score = 0.50 * (sil_consensus * (1 - 0.5 * pac)) + 0.50 * seed_nmi_stability`:

| Config ID | Parameters (`screen_gamma`, `alpha`, `beta`, `linkage`, `spear_cap`) | `sil_consensus` | `pac` | `seed_nmi_stability` | Unlabeled Score | Mean Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`C4` (Selected)** | `0.8`, `0.30`, `1.5`, `average`, `1500` | **0.6767** | 0.5606 | **0.8821** | **0.6881** | 0.644 |
| `C2` | `1.1`, `0.30`, `2.0`, `complete`, `1000` | 0.6510 | **0.5424** | 0.7963 | 0.6396 | 0.625 |
| `C0` | `0.6`, `0.25`, `1.5`, `complete`, `1500` | 0.6462 | 0.5577 | 0.8003 | 0.6370 | 0.639 |
| `C5` | `0.6`, `0.35`, `2.5`, `complete`, `2000` | 0.6492 | 0.5486 | 0.7757 | 0.6273 | **0.587** |
| `C3` | `0.8`, `0.20`, `1.0`, `complete`, `1500` | 0.6468 | 0.5636 | 0.7659 | 0.6191 | 0.635 |
| `C1` | `0.8`, `0.30`, `1.5`, `complete`, `1500` | 0.6263 | 0.5606 | 0.7380 | 0.5987 | 0.637 |

Config **`C4`** (`unlabeled_score = 0.6881`) won unambiguously on unlabeled stability (`0.8821`) and consensus silhouette (`0.6767`), and its defaults were locked into `SpecDualEC` prior to Phase 5 freeze.

---

## 3. Full Development Leaderboard (`n = 23` Dev Datasets, Stop Rule Check)

### 3.1 Oracle `K` (`10` seeds) and Estimated `K` (`5` seeds) Performance

| Rank (Oracle) | Method | Oracle ARI | Oracle NMI | Est-`K` ARI | Est-`K` NMI | Est-`K` Mean `k_found` (`|err|`) | Mean Runtime (s) | Seed-42 Peak Mem (MB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`specdual_ec`** | **0.3617** | **0.4150+** | **0.3600** | 0.4163 | 3.713 (`1.504`) | 0.872 | 35.59 |
| 2 | `specdual_uniform` | 0.3594 | — | 0.3536 | **0.4187** | 3.930 (`1.600`) | 0.816 | 35.55 |
| 3 | `specdual_noscreen` | 0.3535 | — | 0.3569 | 0.4055 | 3.539 (`1.209`) | 0.797 | 35.55 |
| 4 | `sc3_bulk` | 0.3054 | 0.3349 | 0.1938 | 0.3403 | 9.652 (`6.783`) | 1.177 | 38.08 |
| 5 | `specdual_euconly` | 0.2816 | — | 0.2674 | 0.3452 | 3.783 (`1.678`) | 0.646 | 24.49 |
| 6 | `safe_hc` | 0.2708 | 0.3104 | 0.2578 | 0.3535 | 5.443 (`3.061`) | 1.286 | 18.69 |
| 7 | `spectral` | 0.2693 | 0.2961 | 0.2764 | 0.3219 | 3.304 (`1.304`) | **0.064** | **7.03** |
| 8 | `agglomerative` | 0.2469 | 0.2845 | 0.2305 | 0.2730 | 2.913 (`1.087`) | 0.194 | 7.13 |
| 9 | `gmm` | 0.2453 | 0.2786 | 0.2002 | 0.2886 | 5.913 (`3.478`) | 0.737 | 14.71 |
| 10 | `monti_cc` | 0.2215 | 0.2701 | 0.2140 | 0.2616 | 3.017 (**`0.930`**) | 3.077 | 18.68 |
| 11 | `kmeans` | 0.2115 | 0.2633 | 0.2272 | 0.2639 | 2.643 (`0.974`) | 0.547 | 14.06 |
| 12 | `cohirf` | 0.1306 | 0.1753 | 0.1646 | 0.1992 | 2.722 (`0.965`) | 0.409 | 13.05 |
| 13 | `hdbscan` | 0.0670 | 0.1118 | 0.0670 | 0.1118 | 1.783 (`1.435`) | 0.697 | 7.44 |

- **Stop Rule Verdict:** **PASSED (`0.3617 >= 0.2453` median baseline)**, exceeding #1 Phase 2 baseline `sc3_bulk` by **`+0.0564` Oracle ARI** (`14 W / 2 T / 7 L`) and leading Estimated-`K` ARI by **`+0.0836`** over top baseline `spectral` (`0.3600` vs `0.2764`, almost zero Oracle-vs-EstK degradation while `sc3_bulk` collapsed `-0.1116` ARI to `0.1938`).
- **Real `bladderbatch` (uncorrected evaluation, oracle K=3 cancer types):** `specdual_uniform = 0.3040`, `specdual_ec = 0.2823`, `specdual_noscreen = 0.2609`, `specdual_euconly = 0.2544`.

### 3.2 Ablation & Per-Dataset Attribution
1. **Multi-metric non-Euclidean views (`specdual_ec` vs `specdual_euconly`):** Dropping Pearson/Spearman/Cosine-kNN views reduces dev Oracle ARI by **`-0.0801`** (`0.3617 -> 0.2816`) and Est-`K` by **`-0.0926`** (`0.3600 -> 0.2674`), driven by collapses on `synth_sparse_highdim` (`0.9867 -> 0.1937`), `synth_highdim_tnoise` (`1.0000 -> 0.6189`), `dermatology` (`0.9091 -> 0.7097`), and `mll` (`0.5452 -> 0.4021`).
2. **MAD+tail feature screening (`specdual_ec` vs `specdual_noscreen`):** Removing screening reduces Oracle ARI (`0.3617 -> 0.3535`) with sharp losses on high-noise gene arrays: `srbct` (`0.2371 -> 0.0604`), `mll` (`0.5452 -> 0.4561`), `leukemia` (`0.2440 -> 0.1621`), and `lung` (`0.3832 -> 0.3252`).
3. **Floored error-weighted `w_m + D_H` consensus (`specdual_ec` vs `specdual_uniform`):** Adds modest positive improvement in both Oracle (`0.3617` vs `0.3594`) and Est-`K` (`0.3600` vs `0.3536`), with clearest wins on `srbct` (`0.2371` vs `0.2096`), `leukemia` (`0.2440` vs `0.2211`), and `gli` (`0.1325` vs `0.0984`), while losing slightly on `dlbcl` (`-0.0176` vs `sc3_bulk 0.1387`).

---

## 4. Development Perturbation Curves (`6` Datasets × `6` Corruptions × `4` Levels × `3` Seeds)

Mean ARI across perturbed severity levels `[0.25, 0.50, 0.75]` (`results_v3/aggregated/dev_perturbation_summary.csv`):

| Perturbation Type | Baseline Level `0.0` (`specdual_ec` / `sc3_bulk`) | `specdual_ec` (levels > 0) | `sc3_bulk` | `safe_hc` | `spectral` | `kmeans` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`norm_scale`** | 0.6663 / 0.5288 | **0.6245** | 0.4119 | 0.2901 | 0.3116 | 0.2171 |
| **`dropout`** | 0.6663 / 0.5288 | **0.6108** | 0.5079 | 0.3871 | 0.3259 | 0.2919 |
| **`outliers`** | 0.6663 / 0.5288 | **0.5780** | 0.4206 | 0.3145 | 0.3581 | 0.2808 |
| **`t_noise`** | 0.6663 / 0.5288 | **0.5343** | 0.5039 | 0.3692 | 0.3520 | 0.2988 |
| **`gaussian`** | 0.6663 / 0.5288 | **0.5257** | 0.4372 | 0.3559 | 0.3310 | 0.2878 |
| **`batch_shift`** | 0.6663 / 0.5288 | **0.2064** | 0.1695 | 0.1497 | 0.1193 | 0.1552 |

`specdual_ec` ranked **#1 across all 6 perturbation types** on development data, showing largest resilience under multiplicative `norm_scale` (`+0.2126` vs `sc3_bulk`) and sample `outliers` (`+0.1574` vs `sc3_bulk`). Performance drops on strong un-deflated `batch_shift` (`0.2064`), leaving cross-batch shift explicitly outside `specdual_ec`'s standalone claim scope unless paired with batch adjustment.

---

## 5. Verification Status
- `tests/test_newalgo_v3.py`: `2 passed` covering determinism, oracle/est-`K`, `p >> n`, Student-t sparse signals, imbalanced norm scaling, and tiny `n=2`.
- Config `C4` is ready for SHA-256 code freeze and preregistration in Phase 5 (`reports_v3/prereg.md`).
