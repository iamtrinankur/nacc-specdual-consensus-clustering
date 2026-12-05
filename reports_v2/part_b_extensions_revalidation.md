# Part B: Regime Selector (`NACC_Auto`) & Held-Out Re-Validation of Extensions

**Date:** 2026-12-03  
**Frozen Implementation:** [src/extensions_v2/auto_nacc.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/src/extensions_v2/auto_nacc.py) (`SHA-256 prefix 5f64ea73f2d9f579`, frozen in `reports_v2/prereg.md` §5 prior to held-out runs)  
**Updated Ledger:** [reports_v2/improvements_ledger_v2.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports_v2/improvements_ledger_v2.csv)

---

## 1. Label-Free Regime Selector (`NACC_Auto`) Design & Dev Calibration (Task B1)

`diagnose_data_regime(X, n_clusters)` inspects unlabeled standardized `X` in four deterministic stages calibrated exclusively on the 8 development datasets (`results_v2/aggregated/part_b_dev_calibration.csv`):
1. **Stage 1 (`G5` Rank-1 Global Batch Gate):** Calls `detect_and_deflate_batch_factor` (`pc1/pc2 >= 2.0`, `pr1 >= 0.50`, `ch_def >= 1.25 * ch_raw`, `sil_def >= sil_raw + 0.03`).
2. **Stage 2 (`G4+G9` Multivariate Outlier Tail Gate):** Computes `k`-NN median distance MAD `z`-scores `z_out` and quantile ratios `q_95/q_50` and `q_97.5/q_50`; triggers `NACC_G4_AdaptiveOutlier` when `(fz45 >= 0.040 and q95_ratio >= 2.35)` or `(fz6 >= 0.030 and q975_ratio >= 2.80)`.
3. **Stage 3 (`G6` Sparse High-D Multimodal Gate):** Checks `p >= 250`, fraction of features with high `WinsorBC` (`w_bc > 0.75`) `<= 0.12`, and silhouette lift on top-35 `WinsorBC` features vs. full space `>= 0.14`; triggers `NACC_G6_Pareto`.
4. **Stage 4 (Do-Nothing Default):** Otherwise executes standard `NACC_V6_hybrid`.

**Development Calibration (`8` dev datasets × `3` seeds + `5` dev cohorts × `3` outlier levels):**
- **Dev Clean (`8` cohorts):** **0% false triggers** on all 6 clean dense cohorts (`wdbc, leukemia, colon, srbct, lung, synth_hetero_reliability` all stayed `V6_default`, `ΔARI = 0.0000`), while triggering `G5+G6` on `synth_batch_shift` (`0.1582 -> 1.0000`) and `G6` on `synth_sparse_highdim` (`0.1049 -> 1.0000`).
- **Dev Outliers (`0.17` [5%], `0.25` [7.5%], `0.50` [15%]):** **100% hit rate (`15/15` cases)**, lifting `wdbc` (`0.556 -> 0.694`, `0.505 -> 0.706`, `0.077 -> 0.636`), `synth_hetero_reliability` (`0.000 -> 0.877`, `0.879`, `0.657`), `srbct` (`+0.30`–`+0.37`), and `leukemia` (`+0.21`).

---

## 2. Held-Out Evaluation of `NACC_Auto` vs. Unconditional Extensions & Baselines (Task B2)

All 8 comparative statistical tests were Holm-corrected across `m = 8` endpoints (`results_v2/aggregated/part_b_statistical_tests.csv`), reporting dataset-level `p_Holm_ds` (`n = 15` clean / `n = 6` stress) alongside secondary run-level `p_Holm_run`:

| Suite (`n` ds / `n` runs) | Method | Mean ARI | `ΔARI` vs `V6_hybrid` | `p_raw_ds` / `p_Holm_ds` | Sec. `p_Holm_run` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Clean Held-Out (`15` / `75`) | `NACC_V6_hybrid` *(ref)* | `0.1971` | *ref* | *ref* | *ref* |
| Clean Held-Out (`15` / `75`) | **`NACC_Auto`** | **`0.2737`** | **`+0.0767`** | `0.1441` / `0.7007` | **`0.0087`** |
| Clean Held-Out (`15` / `75`) | `NACC_G6_Pareto` | `0.2808` | `+0.0837` | `0.0736` / `0.5000` | **`0.0086`** |
| Clean Held-Out (`15` / `75`) | `NACC_G5_BatchDeconfound` | `0.1984` | `+0.0013` | `0.3173` / `0.9519` | `0.0678` |
| Clean Held-Out (`15` / `75`) | `NACC_G4_AdaptiveOutlier` | `0.3009` | `+0.1038` | `0.1401` / `0.7007` | **`0.00039`** |
| Outliers Stress (`6` / `54`) | `NACC_V6_hybrid` *(ref)* | `0.0013` | *ref* | *ref* | *ref* |
| Outliers Stress (`6` / `54`) | **`NACC_Auto`** | **`0.2156`** | **`+0.2143`** | `0.0625` / `0.5000` | **`5.29e-6`** |
| Outliers Stress (`6` / `54`) | `NACC_G4_AdaptiveOutlier` | `0.2166` | `+0.2153` | `0.0625` / `0.5000` | **`5.29e-6`** |
| Batch Stress (`6` / `54`) | `NACC_V6_hybrid` *(ref)* | `0.1429` | *ref* | *ref* | *ref* |
| Batch Stress (`6` / `54`) | `NACC_Auto` | `0.2833` | `+0.1403` | `0.5000` / `1.0000` | `0.0258` |
| Batch Stress (`6` / `54`) | `NACC_G5_BatchDeconfound` | `0.1423` | `-0.0007` | `0.7500` / `1.0000` | `0.3270` |

**Trigger Rates & Failure Analysis (`results_v2/aggregated/part_b_trigger_rates.json`):**
- **Clean Held-Out (`75` runs):** `V6_default = 50/75 (66.7%)` (`0.000` degradation on all 10 default cohorts: `cns, dermatology, dlbcl, gli, lymphoma3, mll, ovarian, parkinsons, smk, synth_nonlinear_manifold`), avoiding the `-0.230` `mll` collapse (`0.562 -> 0.332`) of unconditional `G6`. `NACC_Auto` activated `G6` on `3/15` cohorts (`synth_highdim_tnoise` **`0.034 -> 1.000`**, `synth_imbalanced_omics` `1.000 -> 1.000`, `arcene` `0.046 -> 0.030`), `G4` on `prostate` (`0.025 -> 0.205` — genuine heavy tail), and `G5` on `breast_vantveer` (`0.005 -> 0.025`). Overall non-default trigger rate on clean held-out: `33.3%` (`6.7%` `G4`, `6.7%` `G5`, `20.0%` `G6`), with net positive clean gain (`+0.0767`) and only one minor negative trigger (`arcene -0.016`).
- **Outliers Stress (`54` runs):** **`100%` hit rate (`0.0%` miss rate)** for `G4` (`0.0013 -> 0.2156`, vs `KMeans 0.072`, `GMM3WD 0.167`).
- **Batch Stress (`54` runs):** **`85.2%` miss rate** for rank-1 `G5` (`14.8%` hit rate), confirming `NACC_Auto` inherits `G5`'s rank-1 blind spot on block/multiplicative `batch_effect` (`NACC_Auto` only gained `+0.1403` incidentally because `G6` fired on 14/54 runs).

---

## 3. Validation on Unseen Stress Regimes & Real `bladderbatch` (Task B3)

Evaluated in `results_v2/raw/part_b_unseen_stress.csv`:
1. **Unseen Outlier Fractions (`0.05, 0.10, 0.20, 0.35` across `cns, mll, dermatology, synth_imbalanced_omics`):** `NACC_Auto` and `G4` both lifted mean ARI **`0.011 -> 0.351`** (`+0.340` over `NACC_V6_hybrid`, vs `KMeans 0.132`).
2. **Unseen Sparsity Levels (`n_informative = 10, 20, 40, 80` in `p=600`):** `NACC_Auto` lifted mean ARI **`0.269 -> 0.710`** (vs unconditional `G6 = 0.840`).
3. **Unseen Batch Structures:**
   - `nonlinear_warp_batch`: `G5` lifted ARI `0.229 -> 0.947` (`ari_batch 0.769 -> 0.083`) and **`NACC_Auto` hit `1.000`** (`ari_batch = 0.058`).
   - `block_3batch` & `multifactor_4batch`: **Both `G5` and `NACC_Auto` failed completely** (`ARI = -0.001` [`ari_batch = 1.000`] and `0.051` [`ari_batch = 0.755`]), directly motivating **Part C1**.
4. **Real Batch-Confounded Cohort (`bladderbatch`, Leek et al. 2010; `57 × 22,283`, 5 real batches, 3 cancer classes):** Neither `G5` nor `NACC_Auto` triggered rank-1 deflation (`ARI = 0.308`, `NMI = 0.422`, `ari_batch = 0.141`, identical to `NACC_V6_hybrid`), trailing `KMeans` (`0.404 ARI`, `0.375 NMI`) and `NACC_G6_Pareto` (`0.397 ARI`, `0.533 NMI`).

---

## 4. Re-Assessed Extension Verdicts (Task B4)

No verdict is upgraded without a Holm-corrected dataset-level test supporting broad superiority (`reports_v2/improvements_ledger_v2.csv`):

| Extension / Gap | Held-Out Clean (`n=15`) | Held-Out Stress (`n=6`) | Unseen Stress & `bladderbatch` | Updated Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`NACC_G7_BootstrapFP`** (`G7`) | N/A *(descriptive CIs)* | Disjoint CIs in **`6/6`** cohorts (`width 0.068–0.163`) | — | **`supported`** *(descriptive within-sample CIs; coverage audited in C4)* |
| **`NACC_Auto`** (`B1+B2`) | `+0.0767` (`p_Holm_ds=0.70`, `p_Holm_run=0.0087`); `0%` loss on `10` default ds | Outliers: `100%` hit, `+0.2143` (`p_Holm_ds=0.50`, `p_Holm_run=5.3e-6`); Batch: `85%` `G5` miss | Fixes `0.05–0.35` outliers & `nonlinear_warp`; fails `block_3batch`, `multifactor_4batch`, `bladderbatch` | **`partially_supported`** *(clean-safe & 100% outlier gate; fails non-rank-1 batch)* |
| **`NACC_G4_AdaptiveOutlier`** (`G4+G9`) | `+0.1038` (`p_Holm_ds=0.70`, `p_Holm_run=0.00039`); helps `ovarian/prostate`, hurts `dlbcl` | `+0.2153` (`p_Holm_ds=0.50`, `p_Holm_run=5.3e-6`) | Fixes `0.05–0.35` unseen outliers (`+0.340`) | **`partially_supported`** |
| **`NACC_G6_Pareto`** (`G6`) | `+0.0837` (`p_Holm_ds=0.50`, `p_Holm_run=0.0086`); `1.000` on `tnoise`, `-0.230` on `mll` | — | Strong on sparse `n_inf=10..80` (`0.840`) & `bladderbatch` NMI (`0.533`) | **`partially_supported`** |
| **`NACC_G5_BatchDeconfound`** (`G5`) | `+0.0013` (`p_Holm_ds=0.95`) | `-0.0007` (`p_Holm_ds=1.00`) | Solves `nonlinear_warp` (`0.947`); fails `block_3batch`, `multifactor_4batch`, `bladderbatch` | **`partially_supported`** *(or `not_supported` on multi-factor/block batch)* |

**Figure:** [fig_b1_nacc_auto_comparison.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_b1_nacc_auto_comparison.png).
