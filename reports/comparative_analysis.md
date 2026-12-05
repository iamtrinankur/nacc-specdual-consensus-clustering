# Phase 6 Comparative Analysis: NACC vs. Baselines, Ablations, Feature Optimizers & Stress Regimes

**Sources:** Verified tables in [method_ranks.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/method_ranks.csv), [statistical_tests.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/statistical_tests.csv), [friedman_summary.json](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/friedman_summary.json), [ablation_overall.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/tables/ablation_overall.csv), [ari_by_dataset_mean_std.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/tables/ari_by_dataset_mean_std.csv), [nmi_by_dataset_mean_std.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/tables/nmi_by_dataset_mean_std.csv), [robustness_auc_summary.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/tables/robustness_auc_summary.csv), [cluster_fingerprints.json](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/raw/cluster_fingerprints.json), and [diagnostics.json](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/aggregated/diagnostics.json).

---

## 1. Overall Ranking, Best/Worst Methods & Statistical Significance

- **Omnibus Friedman Test (8 datasets × 23 methods):**
  - ARI differences across methods are statistically significant ($\chi^2 = 42.49$, $p = 0.00545$); Silhouette differs strongly ($\chi^2 = 70.85$, $p = 4.87 \times 10^{-7}$); NMI does not reach significance across the 8-dataset block ($\chi^2 = 26.60$, $p = 0.2267$) due to shared floor ties on `colon` and `synth_batch_shift`.
- **Top Overall Performers:**
  1. `NACC_V6_hybrid` achieves the **best average ARI rank (6.375)** across all 23 methods (`0.3948` mean ARI, `0.4345` mean NMI, `4.043s` mean runtime).
  2. `NACC_V6_ga` reaches the **highest raw mean ARI (0.3982)** and **mean NMI (0.4404)** (avg rank `8.375`), at `6.402s` mean runtime (`58%` slower than `NACC_V6_hybrid`).
  3. `NACC_V6_pso` (`0.3938` ARI, avg rank `6.625`, `3.978s`) closely matches `NACC_V6_hybrid`.
  4. The strongest non-NACC baselines are `GMM` (`0.2879` ARI, rank `9.0`), `Spectral` (`0.2797` ARI, rank `14.5`, fastest at `0.041s`), `Ensemble_CSPA` (`0.2720`), `Lit_SPEC_2026` (`0.2707`), `StdConsensus_EAC` (`0.2701`), and `Lit_DIVI_2026` (`0.2696`).
- **Worst Performers Overall:** `Hierarchical_Ward` (`0.2414` ARI, rank `16.94`) and `Lit_SCMax_2025` (`0.2414`, rank `16.94` — because at fixed $K$, `SCMax`'s $k$-selection objective still returns the fixed-$K$ Ward linkage cut), followed by `Lit_GMM3WD_2026` (`0.2535` ARI, rank `16.25`) and `Lit_LWEC_2018` (`0.2590`, rank `14.75`).
- **Paired Wilcoxon + Holm-Bonferroni (`NACC_V6_hybrid` vs. all comparators across 80 dataset-seed runs):**
  - `NACC_V6_hybrid` outperforms **all 14 classical and Phase 2 literature baselines** significantly ($p_{\text{Holm}} \le 0.00424$ vs `GMM`, $p_{\text{Holm}} = 0.00157$ vs `Lit_DIVI_2026`, $p_{\text{Holm}} \le 9.88 \times 10^{-5}$ against `StdConsensus_EAC`, `Lit_SPEC_2026`, `Ensemble_CSPA`, `Ensemble_MCLA`, `Lit_SDGCA_2024`, `Lit_GPEC_2025`, `Lit_LWEC_2018`, `Lit_GMM3WD_2026`, `Hierarchical_Ward`), with mean ARI improvements of `+0.107` to `+0.153` and positive Cliff's $\delta$ (`+0.189` to `+0.300`).
  - `NACC_V6_hybrid` also significantly outperforms `NACC_V6_filter` (`+0.0491`, $p_{\text{Holm}} = 0.0353$), `NACC_V2` (`+0.1187`, $p_{\text{Holm}} = 0.00015$), `NACC_V4_hybrid` (`+0.0141`, $p_{\text{Holm}} = 0.00491$), and `NACC_V5_hybrid` (`+0.0085`, $p_{\text{Holm}} = 0.00491$). Differences vs `NACC_V6_pso` (`+0.0010`, $p_{\text{Holm}} = 1.0$), `NACC_V6_ga` (`-0.0035`, $p_{\text{Holm}} = 1.0`), and `NACC_V3_hybrid` (`+0.0105`, $p_{\text{Holm}} = 0.219$) are statistically indistinguishable.

---

## 2. Per-Dataset Behavior & Failure Modes

| Dataset ($n \times p, K$) | Top Method (Mean ARI ± Std) | `NACC_V6_hybrid` ARI | Worst Method (Mean ARI) | Regime Explanation |
| :--- | :--- | :---: | :--- | :--- |
| `wdbc` ($569 \times 30, 2$) | `Spectral` (`0.761 ± 0.000`) | `0.684 ± 0.022` | `NACC_V6_filter` (`0.529`) | Moderate-D continuous biomedical features favor RBF spectral affinity; aggressive univariate filtering harms feature coverage. |
| `leukemia` ($72 \times 7129, 2$) | `NACC_V3_hybrid` (`0.386 ± 0.140`) | `0.337 ± 0.132` | `Lit_SCMax_2025` (`0.082`) | Feature weighting unlocks `V3` (`+0.182` over `V2`), though `V4–V6` variance rises on small $n=72$. |
| `colon` ($62 \times 2000, 2$) | `GMM` (`0.004 ± 0.025`) | `-0.009 ± 0.007` | `Spectral` (`-0.023`) | **All 23 methods fail (near-random ARI)** due to dominant biological/tissue noise orthogonal to tumor label. |
| `srbct` ($83 \times 2308, 4$) | `NACC_V6_ga` (`0.477 ± 0.160`) | `0.463 ± 0.144` | `Ensemble_CSPA` (`0.042`) | High-D multi-class gene expression rewards perturbation-evaluated feature optimization (`0.076 -> 0.463`). |
| `lung` ($203 \times 12600, 5$) | `NACC_V6_filter` (`0.581 ± 0.125`) | `0.555 ± 0.115` | `Lit_SCMax_2025` (`0.082`) | Ultra-high-D (`p/n = 62`) imbalanced 5-class regime shows strong monotonic NACC gain (`0.159 -> 0.555`). |
| `synth_sparse_highdim` ($180 \times 500, 4$) | `NACC_V6_filter` (`0.156 ± 0.090`) | `0.097 ± 0.123` | `Ensemble_CSPA` (`-0.007`) | **Diagnostic 1:** Only 30% of true informative features survive `(q90-q10)/mad` pre-screening (`top30_recall=0.30`). |
| `synth_batch_shift` ($240 \times 300, 3$) | `NACC_V6_filter` (`0.201 ± 0.072`) | `0.163 ± 0.012` | `Spectral` (`0.146`) | **Diagnostic 2:** Every algorithm locks onto technical batches (`ari_batch=0.74–0.79`, `ari_true=0.16–0.20`). |
| `synth_hetero_reliability` ($210 \times 200, 3$) | `GMM` / `Lit_DIVI_2026` (`0.993`) | `0.870 ± 0.042` | `NACC_V6_filter` (`0.624`) | Parametric diagonal Gaussian likelihood resolves overlapping clusters cleaner than subsampled spectral consensus. |

---

## 3. Ablation Study (`V1 -> V6`) & Internal vs. External Metric Divergence

From [ablation_overall.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/results/tables/ablation_overall.csv) and `fig2_ablation_progression.png`:
- `V1` (`0.2690` ARI, `0.2996` NMI, `0.319s`) $\to$ `V2` (`0.2761` ARI, `0.3064` NMI, `1.453s`): Adding noise-aware multi-view base clustering yields `+0.0071` mean ARI (`wdbc` `0.664 -> 0.685`, `srbct` `0.047 -> 0.076`, `lung` `0.159 -> 0.176`).
- `V2` $\to$ `V3` (`0.3843` ARI, `0.4306` NMI, `3.797s`): **Largest single-stage contribution (`+0.1082` mean ARI)**, driven by feature optimization on `srbct` (`+0.384`), `lung` (`+0.261`), and `leukemia` (`+0.182`). Conversely, `V3` slightly lowers ARI on `synth_hetero_reliability` (`0.920 -> 0.864`) where feature weighting shrinks variance on overlapping clusters.
- `V3` $\to$ `V4` (`0.3807` ARI): Sample stability $R_m$ without error weighting improves `lung` (`0.437 -> 0.485`) but reduces `leukemia` (`0.386 -> 0.321`), reflecting `Diagnostic 3`'s finding that a fixed `0.80` Core threshold leaves too few Core anchors under subsampling (`Core=0.457`, `Halo=0.458`, `Uncertain=0.086` globally; `Core=0.011` on `synth_sparse_highdim`).
- `V3` $\to$ `V5` (`0.3862` ARI) $\to$ `V6` (`0.3948` ARI, `0.4345` NMI): Partition error weights $w_m$ plus dissimilarity $D_H$ stabilize `lung` sequentially (`0.485 -> 0.511 -> 0.555`) and combine synergistically in `V6`, outperforming `V4` and `V5` individually ($p_{\text{Holm}} = 0.0049$).
- **Silhouette Inversion Phenomenon:** Raw full-space Silhouette decreases from `V2` (`0.1200`) to `V6` (`0.1013`) while external ARI rises from `0.276` to `0.395`. In `p = 2,308–12,600` datasets, isotropic noise axes dominate full-space Euclidean variance; partitions aligned with sparse biological subtypes therefore score lower raw full-space Silhouette than variance-splitting partitions along uninformative high-variance directions.
- **Downstream Supervised Probes (Seeds 42–44):** All methods produce near-saturated `RF` accuracy (`0.953–0.958`), `SVM` (`0.927–0.928`), and `KNN` (`0.864–0.870`). Adding cluster centroid distances slightly helps `NACC_V6_hybrid` KNN (`0.8644 -> 0.8667`) and `NACC_V6_ga` KNN (`0.8655 -> 0.8683`), while raw weighted features show negligible aggregate supervised lift over unweighted inputs (`0.9563 -> 0.9554` RF) because informative features are already separable to supervised classifiers on clean datasets.

---

## 4. Optimizer Trade-off: Hybrid vs. GA vs. PSO vs. Filter

- `NACC_V6_ga` (`0.3982` ARI, `6.402s`) edges `NACC_V6_hybrid` (`0.3948`, `4.043s`) by `+0.0034` ARI ($p_{\text{Holm}} = 1.0$) while costing **58% more compute**; `NACC_V6_pso` (`0.3938` ARI, `3.978s`) essentially ties hybrid.
- `NACC_V6_filter` runs twice as fast (`2.079s`) and beats metaheuristics on `lung` (`0.581`) and `synth_sparse_highdim` (`0.156`), **but collapses** on `wdbc` (`0.529` vs `0.684`) and `synth_hetero_reliability` (`0.624` vs `0.870`) where aggressive univariate gating distorts dense correlated features. Thus `NACC_V6_hybrid` sits near the Pareto knee on accuracy vs runtime (`fig5_runtime_vs_ari.png`).

---

## 5. Stress Regimes, Cluster Fingerprints & Empirical Failures

1. **Multi-Perturbation Robustness (`3,456` runs):** `NACC_V6_hybrid` leads overall AUC (`0.2899` vs `Lit_GMM3WD_2026` `0.2663`, `Lit_SDGCA_2024` `0.2660`) and ranks #1 on `feature_dropout` (`0.4004`), `sample_resampling` (`0.3832`), `additive_noise` (`0.3186`), `batch_effect` (`0.2705`), and `distribution_shift` (`0.2538`).
2. **Critical Failure on `outliers` (`0.1128` AUC vs `Lit_GMM3WD_2026` `0.2112`):** On `synth_hetero_reliability`, `NACC_V6_hybrid` collapses from `ARI = 0.442` (clean mean across 6 robustness datasets) to `0.108` at level `0.25` and `-0.004` at `0.75` because K-means/Ward base learners devote clusters to gross high-D outliers while collapsing inliers.
3. **Stability–Confounding Paradox:** Under `additive_noise`, `NACC_V6_hybrid` sample stability drops monotonically (`0.748 -> 0.614`) as ARI drops (`0.442 -> 0.158`), properly flagging ambiguity. Under `batch_effect`, `distribution_shift`, and `outliers`, ARI crashes (`0.442 -> 0.101 / 0.100 / -0.004`) while `mean_stability` **rises** (`0.748 -> 0.839 / 0.852 / 0.878`) and `core_frac` jumps (`0.438 -> 0.667 / 0.712 / 0.755`) because structured confounding locks the entire ensemble into a consistently wrong partition. Conversely, `Lit_DIVI_2026` (`0.999`) and `Lit_GMM3WD_2026` (`0.996`) display extreme GMM posterior overconfidence regardless of failure.
4. **Heterogeneous Cluster Reliability Fingerprints (`fig4_cluster_fingerprints.png`):** `lung` exhibits a `0.5791` reliability spread (`C3 = 0.8211` stable vs `C2 = 0.2420` fragile minority cluster `n=6`); `leukemia` shows `0.3520` spread (`C0 = 0.6974` vs `C1 = 0.3454`); `synth_hetero_reliability` recovers designed class heterogeneity (`C1 = 0.7825` vs `C2 = 0.6273`, spread `0.1552`, `Uncertain` rate `0.114` on true noisy `class 2` vs `0.014` on `class 1`).
