# Gap Discovery, Verification, and Extensions

## 1. Method of Gap Discovery and Verification

Candidate gaps were identified from three verified project sources. First, the Noise-Aware Consensus Clustering (NACC) specification (`reports/phase1_report.md`) revealed fixed heuristics including `(q90 - q10) / mad` feature initialization, four-term objective scalarization (`λ₁–λ₄`), static Core/Halo cutoffs (`0.80 / 0.50`), confounding sensitivity, and point-valued cluster reliability profiles. Second, Phase 2 initially audited 54 papers (`43 VERIFIED`, `11 VERIFIED_METADATA_ONLY`) across four time buckets—`Archived/Foundational` (16), `Late 2025` (12), `Early 2026` (11), and `Late 2026` (15)—which expanded during the Phase 7 citation audit to `54 + 7 = 61` verified papers (`50 VERIFIED`, `11 VERIFIED_METADATA_ONLY`, `0 UNVERIFIED`) in `literature/papers.csv`, `literature/bibliography.bib`, and `literature/review.md`. Third, Phase 5 and Phase 6 evaluations (`1,840` benchmark runs, `3,456` perturbation curves, `8` fingerprints, and `3` diagnostic probes in `reports/comparative_analysis.md` and `results/aggregated/diagnostics.json`) exposed concrete failure regimes.

In `gaps/verification_log.md`, ten search queries (`Q1`–`Q10`) were executed across the arXiv API (`export.arxiv.org`), OpenAlex (`api.openalex.org`), Crossref, and web search covering conformal clustering sets (`Q1`), batch-invariant consensus (`Q2`), Pareto/metaheuristic UFS (`Q3`, `Q9`), three-way/core-halo consensus (`Q4`), sample abstention (`Q5`), multimodality/dip and kurtosis/bimodality priors (`Q6`, `Q10`), scalable anchor consensus (`Q7`), and stability fingerprints (`Q8`). Each candidate received one of three classifications: **Already Addressed** (solved in retrieved literature), **Partially Addressed** (related methods exist, yet tested NACC gaps remain), or **Genuinely Unresolved**—strictly meaning *unresolved in the literature as searched*, not proven novel.

---

## 2. Complete Candidate Gap Table (`G1`–`G9`)

Table 1 lists all nine candidate gaps from `gaps/candidates.md` and `gaps/verification_log.md`. **G1 and G2 are already addressed and are NOT claimed as contributions.** Detailed verification evidence follows the table so columns remain readable without truncation.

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

## 3. Ranking and Shortlist Selection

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

## 4. Implementation and Validation of Shortlisted Gaps

All extensions implement the label-free `ClusteringMethod` interface (`reports/phase8_report.md`) and were evaluated against `NACC_V6_hybrid` (`6` clean cohorts × `5` seeds `[42..46]` = `30` runs; `5` stress cohorts × `3` levels `[0.25, 0.50, 0.75]` × `3` seeds = `45` runs per perturbation; `5` bootstrap audits). Holm-Bonferroni corrections span all `m = 5` endpoints in `results/aggregated/gap_validation_corrected_stats.csv`, with unit of analysis (`n = datasets` or secondary `n = runs`) stated beside every `p`-value. **Synthetic-data wins are mechanism demonstrations, not evidence of broad generalization.**

### 4.1 Gap `G7`: Descriptive Bootstrap Reliability Fingerprints (`NACC_G7_BootstrapFP`)
- **Hypothesis:** Paired sample bootstrapping across 5-axis perturbations quantifies per-cluster uncertainty and distinguishes heterogeneous cluster fragility.
- **Design:** After fitting `NACC_V6_hybrid`, standardized `X` is perturbed across 5 axes (`additive_noise`, `feature_dropout`, `sample_resampling`, `distribution_shift`, `batch_effect`) at levels `(0.2, 0.4, 0.6, 0.8)` and Hungarian-aligned to clean clusters. Pre-drawn bootstrap index arrays (`n_bootstrap = 200`) resample intersection/union indicators vectorially without refitting, outputting `[0.025, 0.975]` intervals and disjoint-pair checks.
- **Datasets & Results:** Across `wdbc`, `leukemia`, `srbct`, `synth_hetero_reliability`, and `lung` (`results/aggregated/gap_validation_summary.json`), mean 95% width was `0.1016` (`wdbc 0.0476` [spread `0.0942`, `22.90s`], `synth_hetero_reliability 0.0657` [`0.1199`, `16.40s`], `lung 0.1102` [`0.3738`, `69.03s`], `leukemia 0.1322` [`0.3571`, `20.97s`], `srbct 0.1524` [`0.0736`, `17.66s`]). Disjoint cluster pairs appeared in `4/5` datasets (`wdbc` `[0,1]`; `leukemia` `[0,1]`; `synth_hetero_reliability` `[0,2],[1,2]`; `lung` `[0,3],[1,3],[2,3],[3,4]`), with none on `srbct`.
- **Trade-offs & Caveats:** Runtimes span `16.4s–69.0s`, and intervals are **descriptive** within-sample bounds rather than Monte Carlo calibrated coverage intervals. **Verdict:** **`supported`**.

### 4.2 Gap `G6`: Multimodal Priors & Pareto Consensus (`NACC_G6_Pareto`)
- **Hypothesis:** Complementary `DIVI`, winsorized Bimodality Coefficient (`WinsorBC`), and 1D Otsu priors with Pareto consensus recover sparse subspaces missed by baseline NACC.
- **Design:** Three unsupervised priors screen inputs (`p > 300`) by max-normalized fusion and evaluate candidate masks on perturbed `KMeans` views across stability, separation, inverse noise sensitivity, and dimensionality coverage (`0.15` for `p > 80`, `0.45` otherwise). Non-dominated Pareto candidates partition the 24 consensus views uniformly before stability/error fusion.
- **Datasets & Results:** Across `6` clean cohorts (`30` runs), mean ARI rose `0.4443 → 0.5972` (`Δ = +0.1530`, runtime `1.051s` vs `2.118s`), driven by **`synth_sparse_highdim` (`0.0658 → 1.0000`, `Core 0.0322 → 1.0000`, mechanism demonstration)** and `synth_batch_shift` (`0.1596 → 0.4394`). Holm-corrected `p`-values (`m = 5`) are non-significant: `p_raw = 1.0000, p_Holm = 1.0000` (`n = 6` datasets) and `p_raw = 0.2369, p_Holm = 0.4738` (`n = 30` runs).
- **Trade-offs & Failure Cases:** Degraded biomedical cohorts (`wdbc -0.1536`, `leukemia -0.0940`, `srbct -0.0391`) and `synth_hetero_reliability` (`-0.0093`) due to over-sparse Pareto masks. **Verdict:** **`partially_supported`**.

### 4.3 Gap `G5`: Unsupervised Rank-1 Batch Deconfounding (`NACC_G5_BatchDeconfound`)
- **Hypothesis:** Rank-1 SVD gated by singular dominance, loading participation, and residual separation gain suppresses global batch shifts cleanly.
- **Design:** Centered SVD deflates PC1 only when PC1/PC2 variance ratio `≥ 2.0`, loading participation `≥ 0.50`, and residual top-`WinsorBC` `KMeans` separation improves (`CH_def ≥ 1.25·CH_raw` and `Sil_def ≥ Sil_raw + 0.03`), then runs `NACC_V6_hybrid`.
- **Datasets & Results:** Clean 6-dataset ARI rose `0.4443 → 0.5843` (`Δ = +0.1401`), triggering `100%` on `synth_batch_shift` (`0.1596 → 1.0000`, mechanism demonstration) and `0%` on the 5 non-batch cohorts (`Δ = 0.0000` each): `p_raw = 1.0000, p_Holm = 1.0000` (`n = 6` datasets) and secondary `p_raw = 0.0394, p_Holm = 0.1574` (`n = 30` runs). Under `batch_effect` stress (`45` runs across `5` cohorts), ARI barely moved (`0.2472 → 0.2541`, `Δ = +0.0069`; `p_raw = 1.0000, p_Holm = 1.0000` for `n = 5` datasets and `n = 45` runs).
- **Trade-offs & Failure Cases:** Invariant under non-rank-1 block `batch_effect` noise (`wdbc`/`leukemia` unchanged, `srbct +0.0360`). **Verdict:** **`partially_supported`**.

### 4.4 Gaps `G4 + G9`: Adaptive Core/Halo & Outlier Shielding (`NACC_G4_AdaptiveOutlier`)
- **Hypothesis:** Shielding gross multivariate `k`-NN anomalies from centroid fitting and calibrating Core/Halo quantiles prevents outlier collapse and Core scarcity.
- **Design:** Median `k`-NN distance MAD `z`-scores flag anomalies (`z_i > 3.0`, keeping `≥ 72%` inliers); `NACC_V6_hybrid` fits on inliers, assigns shielded points to nearest weighted centroids with penalized stability, and sets `Core/Halo` cutoffs via `clip(q70 - 0.10·std, 0.58, 0.85)` and `clip(q25 + 0.05·std, 0.35, core_t - 0.10)`.
- **Datasets & Results:** Under `outliers` stress (`5` datasets × `3` levels × `3` seeds = `45` runs), mean ARI jumped `0.0419 → 0.3747` (`Δ = +0.3329` mechanism demonstration; `0.1037 → 0.4381` at `0.25`, `0.0246 → 0.3918` at `0.50`, `-0.0027 → 0.2943` at `0.75`), improving all 5 cohorts (`leukemia -0.0004 → 0.2360`, `srbct -0.0008 → 0.3174`, `synth_hetero_reliability -0.0005 → 0.7246`, `wdbc 0.2118 → 0.5695`, `synth_sparse_highdim -0.0008 → 0.0262`). Dataset-level `p_raw = 0.0625` yields `p_Holm = 0.3125` (`n = 5` datasets), and secondary run-level `p_raw = 3.13e-12` gives `p_Holm = 1.56e-11` (`n = 45` runs). Clean `Core` fraction rose `0.4396 → 0.4963` (`0.0322 → 0.3222` on `synth_sparse_highdim`).
- **Trade-offs & Failure Cases:** Unconditional clean trimming (`35` samples on `wdbc`, `2` on `leukemia`) lowered clean ARI (`0.4443 → 0.4176`, `Δ = -0.0267`; `wdbc -0.0711`, `leukemia -0.0945`; `p_Holm = 1.0000` at `n = 6` datasets, `0.2529` at `n = 30` runs). **Verdict:** **`partially_supported`**.

---

## 5. Remaining Limitations and Open Problems

None of `G6`, `G5`, or `G4+G9` improves baseline NACC across every clean and stressed cohort simultaneously. Four open problems remain: (1) **regime gating** so `G6` preserves dense biomedical signal, `G4+G9` spares clean skewed tails, and `G5` handles **non-rank-1/multi-factor batch effects**; (2) **unknown `K` estimation**, since all evaluations supplied oracle ground-truth `K`; (3) **`O(n²)` co-association scaling**, uncoupled from anchor approximations (`G2`); and (4) **formal frequentist coverage simulation** for `G7`'s descriptive intervals.

---

## 6. Summary Table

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
