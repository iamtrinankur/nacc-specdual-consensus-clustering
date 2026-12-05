# Part A: Statistical Strengthening & Component Ablation Analysis

**Date:** 2026-12-03  
**Preregistration:** [reports_v2/prereg.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports_v2/prereg.md)  
**Scope:** 23 frozen original methods (`experiments/registry.py`) evaluated under oracle `K` across **8 development datasets** (`1,840` runs), **15 held-out datasets** (`3,450` runs), and the **combined `n = 23` cohort** (`5,290` runs), plus `3,456` held-out perturbation-curve runs and `6` held-out 5-axis reliability fingerprints.

---

## 1. Executive Verdict on Conclusion Point 1

> **Verdict: `not_supported` (overall superiority & GA/PSO generalization); `partially_supported` (solely for `V5/V6` consensus weighting `w_m + D_H` over `V4` on combined `n = 23`, `p_Holm = 0.0080`)**

On the 8 development datasets, `NACC_V6_hybrid` ranked #1 (`avg_rank = 6.375`, mean ARI `0.3948`) with a significant omnibus Friedman test (`χ² = 42.49, p = 0.00545, n = 8`). **That overall advantage did NOT generalize to the 15 preregistered held-out datasets:**
- On **held-out (`n = 15` datasets)**, the omnibus Friedman test is **not significant** on ARI (`χ² = 26.40, p = 0.2350`), NMI (`χ² = 22.10, p = 0.4537`), or Silhouette (`χ² = 30.50, p = 0.1068`). `NACC_V6_hybrid` drops to **11th/23 by rank (`12.30`) and `0.2014` mean ARI**, trailing `Spectral` (`0.2637`, rank `7.30`), `Lit_GMM3WD_2026` (`0.2264`, rank `8.43`), `Hierarchical_Ward` / `Lit_SCMax_2025` (`0.2498`, rank `10.37`), `Lit_SDGCA_2024` (`0.2161`, rank `10.07`), `GMM` (`0.2226`), and the non-metaheuristic `NACC_V6_filter` (`0.2313` mean ARI, `0.2928` mean NMI).
- On the **combined cohort (`n = 23` datasets)**, the omnibus Friedman test is **not significant** on ARI (`χ² = 13.93, p = 0.9038`) or NMI (`χ² = 20.40, p = 0.5583`). Zero comparisons between `NACC_V6_hybrid` and any classical or literature baseline survive Holm correction (`p_Holm = 1.0000` across all 14 baselines at `n = 23`).
- Across the component ablation chain, **`V2 -> V3_hybrid` (GA/PSO feature optimization) actually lost `-0.0089` mean ARI on held-out (`p_raw = 0.2719`)**, showing that the `+0.1082` dev gain was driven by dev-cohort specifics rather than broad generalization. Only **`V4_hybrid -> V6_hybrid` (`w_m + D_H` error-aware + dissimilarity consensus)** achieves dataset-level Holm significance on combined `n = 23` (`Δ = +0.0139`, `20W/1T/2L`, `p_raw = 0.000295`, `p_Holm(m=27) = 0.00796`, `p_Holm_global(m=54) = 0.0159`, `blocked_boot_p = 0.0005`).

---

## 2. Held-Out Datasets & Experimental Scope (Task A1–A2)

Using the preregistered selection rule (`reports_v2/prereg.md` §1.2) prior to running any clustering method, 15 held-out datasets (`data_v2/datasets_v2.csv`, `data_v2/dataset_cards_v2.md`) were prepared with identical preprocessing (median imputation, zero-variance column removal, `StandardScaler`):
- **Real High-Dimensional Omics (`10`):** `breast_vantveer` (`97×24,188, K=2`), `cns` (`60×7,129, K=2`), `dlbcl` (`77×5,469, K=2`), `gli` (`85×22,283, K=2`), `lymphoma3` (`66×4,026, K=3`), `mll` (`72×12,582, K=3`), `ovarian` (`253×15,154, K=2`), `prostate` (`102×12,600, K=2`), `smk` (`187×19,993, K=2`), `arcene` (`200×9,961, K=2`).
- **Real Clinical Biomedical (`2`):** `dermatology` (`366×34, K=6`), `parkinsons` (`195×22, K=2`).
- **Controlled Synthetic (`3`):** `synth_highdim_tnoise` (`200×600, K=4`), `synth_imbalanced_omics` (`205×400, K=4`), `synth_nonlinear_manifold` (`210×250, K=3`).

All 23 frozen original methods ran 10 seeds (`[42..51]`) per dataset (`3,450` held-out runs, `results_v2/raw/heldout_benchmark_runs.csv`) plus the 8-method × 6-perturbation × 4-level × 3-seed robustness protocol on the 6-dataset subset (`cns, mll, ovarian, prostate, dermatology, synth_highdim_tnoise`; `3,456` runs, `results_v2/raw/heldout_robustness_curves.csv`).

---

## 3. Separate & Combined Method Rankings (Task A3)

### 3.1 Omnibus Friedman & Nemenyi Critical Difference (`α = 0.05`)

| Cohort Split | `n` Datasets | Friedman ARI `χ²` (`p`) | Friedman NMI `χ²` (`p`) | Friedman Sil `χ²` (`p`) | Nemenyi `CD_0.05` | `V6_hybrid` Avg Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Development** | `8` | `42.49` (`0.00545`) | `26.60` (`0.2267`) | `70.85` (`4.87e-7`) | `12.26` | `6.375` (#1/23) |
| **Held-Out** | `15` | `26.40` (`0.2350`) | `22.10` (`0.4537`) | `30.50` (`0.1068`) | `8.95` | `12.300` (#11/23) |
| **Combined** | `23` | `13.93` (`0.9038`) | `20.40` (`0.5583`) | `58.19` (`4.13e-5`) | `7.23` | `10.239` (#2/23) |

Under Nemenyi post-hoc (`CD = 7.23` combined, `8.95` held-out), **zero** method pairs differ significantly from `NACC_V6_hybrid` (`results_v2/aggregated/part_a_friedman_summary.json`).

### 3.2 Benchmark Summary Across Splits (Key Methods)

| Method | Dev ARI (`n=8`, Rank) | Held-Out ARI (`n=15`, Rank) | Combined ARI (`n=23`, Rank) | Combined NMI | Held-Out Runtime / Mem |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Spectral` | `0.2797` (`14.50`) | **`0.2637`** (**`7.30`**) | `0.2693` (**`9.80`**) | `0.2961` | `0.07s / 8.9 MB` |
| `NACC_V6_filter` | `0.3457` (`10.38`) | `0.2313` (`11.90`) | **`0.2711`** (`11.37`) | **`0.3315`** | `3.99s / 60.2 MB` |
| `NACC_V6_ga` | **`0.3982`** (`8.38`) | `0.2020` (`12.53`) | `0.2702` (`11.09`) | `0.3315` | `6.99s / 60.2 MB` |
| `NACC_V6_hybrid` *(ref)* | `0.3948` (**`6.38`**) | `0.2014` (`12.30`) | `0.2686` (`10.24`) | `0.3264` | `5.55s / 60.2 MB` |
| `NACC_V6_pso` | `0.3938` (`6.63`) | `0.2008` (`13.00`) | `0.2679` (`10.78`) | `0.3289` | `5.43s / 60.2 MB` |
| `NACC_V5_hybrid` | `0.3862` (`7.38`) | `0.2031` (`12.43`) | `0.2668` (`10.67`) | `0.3268` | `5.69s / 60.4 MB` |
| `NACC_V3_hybrid` | `0.3843` (`7.31`) | `0.1863` (`15.40`) | `0.2552` (`12.59`) | `0.3218` | `5.06s / 60.4 MB` |
| `NACC_V4_hybrid` | `0.3807` (`8.69`) | `0.1875` (`15.07`) | `0.2547` (`12.85`) | `0.3192` | `5.00s / 60.2 MB` |
| `Hierarchical_Ward` / `SCMax` | `0.2414` (`16.94`) | `0.2498` (`10.37`) | `0.2469` (`12.65`) | `0.2845` | `0.24s / 9.4 MB` |
| `GMM` | `0.2879` (`9.00`) | `0.2226` (`11.53`) | `0.2453` (`10.65`) | `0.2786` | `0.94s / 18.6 MB` |
| `Lit_GMM3WD_2026` | `0.2535` (`16.25`) | `0.2264` (`8.43`) | `0.2358` (`11.15`) | `0.2751` | `6.56s / 22.2 MB` |
| `Lit_DIVI_2026` | `0.2696` (`12.50`) | `0.2143` (`13.13`) | `0.2335` (`12.91`) | `0.2696` | `7.25s / 27.7 MB` |
| `Lit_SDGCA_2024` | `0.2649` (`13.94`) | `0.2161` (`10.07`) | `0.2331` (`11.41`) | `0.2796` | `4.53s / 19.4 MB` |
| `NACC_V2` | `0.2761` (`12.38`) | `0.1952` (`12.77`) | `0.2234` (`12.63`) | `0.2741` | `2.68s / 60.4 MB` |
| `KMeans` (`NACC_V1`) | `0.2690` (`13.44`) | `0.1808` (`13.63`) | `0.2115` (`13.57`) | `0.2633` | `0.64s / 17.9 MB` |

**Why Held-Out Diverged from Dev (`results_v2/aggregated/heldout_benchmark_summary.csv`):**
1. **GA/PSO Noise Overfitting on Low-SNR Binary Cohorts:** On `dlbcl` (`V2 0.050 -> V3 -0.086`), `gli` (`0.096 -> -0.022`), `ovarian` (`0.010 -> -0.037`), `parkinsons` (`-0.079 -> -0.084`, vs `Spectral 0.153`), and `dermatology` (`0.721 -> 0.706`, vs `Spectral 0.935`), `V3..V6` KMeans-driven `F(W)` feature optimization locked onto spurious directions.
2. **Heavy-Tailed Student-t3 Vulnerability:** On `synth_highdim_tnoise`, `NACC_V6_filter` (`0.474` ARI) outperformed `NACC_V6_hybrid` (`0.083`) and `KMeans` (`0.009`) because pure quantile `DIVI` contrast ignores extreme `t_3` tails that capture `F(W)`'s KMeans fitness.
3. **Where NACC Succeeded on Held-Out:** On multi-class transcriptomic cohorts with genuine subtype structure (`lymphoma3`: `0.392 -> 0.724`, `NACC_V6_filter = 0.847`; `mll`: `0.305 -> 0.551`; `synth_imbalanced_omics`: `0.899 -> 1.000`).
4. **Held-Out Perturbation Curves (`3,456` runs, `results_v2/aggregated/heldout_robustness_auc.csv`):** `Lit_GMM3WD_2026` (`0.1856` mean AUC), `StdConsensus_EAC` (`0.1747`), and `Lit_SDGCA_2024` (`0.1716`) outperformed `NACC_V6_hybrid` (`0.1511`), which led only on `distribution_shift` (`0.1722`) and collapsed on `outliers` (`0.0385` vs `Lit_GMM3WD_2026 = 0.1671`).

---

## 4. Pairwise Effect Sizes, Random-Effects, Blocked Bootstrap & Power Analysis (Combined `n = 23` & Held-Out `n = 15`)

Multiple-comparison correction (`Holm-Bonferroni`) was applied jointly across all `m = 27` Part A tests within each split (`22` vs `NACC_V6_hybrid` + `5` non-overlapping ablation step tests) and globally across `m = 54` tests (`results_v2/aggregated/combined_statistical_tests.csv`, `heldout_statistical_tests.csv`).

| Comparison (`A vs B`) | Split (`n` ds) | `ΔARI` `[Boot 95% CI]` | Cohen's `d_z` `[95% CI]` | Cliff's `δ` | `p_raw` / `p_Holm(m=27)` (`n` ds) | `RE p` (`ICC`) / `Blocked Boot p` | `n_80` (`α=0.05` / `Bonf22`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V6_hybrid vs Spectral` | Held (`15`) | `-0.0624` `[-0.120, -0.009]` | `-0.555` `[-1.15, -0.08]` | `-0.302` | `0.0555` / `1.000` | `0.0496` (`0.78`) / `0.027` | `28 / 54` |
| `V6_hybrid vs Spectral` | Comb (`23`) | `-0.0006` `[-0.064, +0.061]` | `-0.004` `[-0.54, +0.38]` | `-0.110` | `0.7578` / `1.000` | `0.9843` (`0.82`) / `0.968` | `>5000` |
| `V6_hybrid vs Ward/SCMax` | Comb (`23`) | `+0.0218` `[-0.037, +0.087]` | `+0.135` `[-0.35, +0.47]` | `-0.062` | `0.5803` / `1.000` | `0.5247` (`0.83`) / `0.494` | `435 / 840` |
| `V6_hybrid vs GMM3WD` | Comb (`23`) | `+0.0328` `[-0.029, +0.104]` | `+0.192` `[-0.26, +0.53]` | `-0.057` | `0.7826` / `1.000` | `0.3661` (`0.80`) / `0.353` | `214 / 415` |
| `V6_hybrid vs KMeans` | Comb (`23`) | `+0.0571` `[-0.001, +0.123]` | `+0.380` `[-0.01, +0.71]` | `+0.002` | `0.3447` / `1.000` | `0.0823` (`0.76`) / `0.057` | `57 / 110` |
| `V6_hybrid vs V6_filter` | Comb (`23`) | `-0.0024` `[-0.050, +0.038]` | `-0.022` `[-0.37, +0.47]` | `+0.004` | `0.7578` / `1.000` | `0.9175` (`0.62`) / `0.954` | `>5000` |
| `V6_hybrid vs V6_ga` | Comb (`23`) | `-0.0016` `[-0.009, +0.005]` | `-0.089` `[-0.46, +0.38]` | `+0.009` | `0.9881` / `1.000` | `0.7757` (`0.00`) / `0.847` | `1003 / 1939` |
| `V6_hybrid vs V6_pso` | Comb (`23`) | `+0.0007` `[-0.005, +0.007]` | `+0.045` `[-0.46, +0.39]` | `+0.013` | `0.8932` / `1.000` | `0.9009` (`0.00`) / `0.948` | `3929 / >5000` |

**Random-Effect & Power Insights:** Dataset-level intra-class correlation (`ICC = 0.62–0.83` vs baselines) confirms that `n = 10` seeds within a dataset are strongly correlated, which is why secondary run-level tests (`n = 150/230`) overstate significance compared to dataset-level random-effects (`RE p`) and 2,000-replicate blocked bootstrap (`Blocked Boot p`). At observed combined effect sizes against `KMeans` (`d_z = 0.380`) and `GMM3WD` (`d_z = 0.192`), detecting a Bonferroni/Holm-corrected difference at 80% power would require **`n = 110` to `415` datasets** (and **`>5,000` datasets** vs `Spectral` where `d_z = -0.004`).

---

## 5. Component-Level Ablation Test (Task A4)

| Ablation Step (`A vs B`) | Dev `ΔARI` (`n=8`) | Held-Out `ΔARI` (`n=15`) | Combined `ΔARI` (`n=23`, W/T/L) | Combined `p_raw` / `p_Holm(m=27)` | Supported Gain? |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `V2 vs V1` *(+Noise Base)* | `+0.0071` | `+0.0144` | `+0.0119` (`12/1/10`) | `0.2914` / `1.0000` | **No** (small positive trend) |
| `V3_hybrid vs V2` *(+GA/PSO)* | `+0.1082` | **`-0.0089`** | `+0.0318` (`10/1/12`) | `0.8076` / `1.0000` | **No** (failed to replicate on held-out) |
| `V4_hybrid vs V3_hybrid` *(+`R_m`)* | `-0.0036` | `+0.0012` | `-0.0005` (`8/3/12`) | `0.5755` / `1.0000` | **No** (neutral/negative) |
| `V5_hybrid vs V3_hybrid` *(+`w_m, D_H`)* | `+0.0020` | `+0.0168` | `+0.0116` (`16/1/6`) | `0.0716` / `1.0000` | **Directional** (`p_run_Holm = 0.00072`) |
| `V6_hybrid vs V4_hybrid` *(+`w_m, D_H`)* | `+0.0141` | `+0.0138` | `+0.0139` (`20/1/2`) | **`0.000295` / `0.00796`** | **Yes** (`p_global54 = 0.0159`) |
| `V6_hybrid vs V5_hybrid` *(+`R_m`)* | `+0.0085` | `-0.0017` | `+0.0018` (`12/1/10`) | `0.5267` / `1.0000` | **No** |
| `V6_hybrid vs V3_hybrid` *(Full Consensus)* | `+0.0105` | `+0.0150` | `+0.0135` (`16/1/6`) | `0.0284` / `0.7389` | **Directional** (`p_run_Holm = 8.6e-5`) |

**Ablation Answer & Simplest Recommended Variant:**
- Neither `V3` (GA/PSO over `V2`), `V4` (`R_m` over `V3`), nor `V6` over `V5` achieves statistically supported gains on held-out or combined data, and `V6_hybrid` is statistically indistinguishable from `V6_ga` (`p = 0.988`), `V6_pso` (`p = 0.893`), and `V6_filter` (`p = 0.758`).
- The **only** statistically robust consensus contribution (`p_Holm = 0.0080` on `n = 23`) is **`w_m + D_H` (error-aware + dissimilarity consensus, `V5`/`V6` over `V4`)**.
- **Exploratory Simplest Variant Note:** **`NACC_V6_filter`** (DIVI contrast filter + error-aware/dissimilarity consensus, skipping heavy GA/PSO optimization) achieves the **highest combined mean ARI (`0.2711`) and NMI (`0.3315`)** and beats `NACC_V6_hybrid` on held-out (`0.2313` vs `0.2014`) in **`3.99s` vs `5.55s`**. However, this recommendation is **exploratory** because `NACC_V6_filter` was selected post-hoc after viewing the held-out results rather than pre-registered. When GA/PSO feature weighting is omitted, `NACC_V5_hybrid` (`0.2668` combined ARI) matches `NACC_V6_hybrid` (`0.2686`) without `R_m`.

---

## 6. Figures Generated

- [fig_a1_heldout_combined_ranks.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_a1_heldout_combined_ranks.png): Held-out (`n=15`) vs. combined (`n=23`) mean ARI across all 23 methods.
- [fig_a2_ablation_combined.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_a2_ablation_combined.png): Component ablation progression (`V1 -> V6`) across dev, held-out, and combined splits.
- [fig_a3_nemenyi_cd_combined.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_a3_nemenyi_cd_combined.png): Combined average rank & Nemenyi Critical Difference (`CD = 7.23`).
- [fig_a4_heldout_robustness_curves.png](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results_v2/figures/fig_a4_heldout_robustness_curves.png): Six-panel noise-response curves on the held-out robustness subset (`3,456` runs).
