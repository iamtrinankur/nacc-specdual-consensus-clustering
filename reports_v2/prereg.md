# Preregistration Protocol & Frozen-Method Manifest (`reports_v2/prereg.md`)

**Preregistered Timestamp:** 2026-12-03T14:10:00+05:30  
**Scope:** Master Prompt 2 — Parts A, B, C, and D  
**Rule:** Written and frozen **BEFORE** downloading any held-out dataset, running any method on held-out datasets, or viewing any held-out experimental results.

---

## 1. Development vs. Held-Out Dataset Separation Policy

### 1.1 Development Datasets (`n_dev = 8`, locked from Master Prompt 1)
The 8 original datasets were used to design, diagnose, and tune `G4`, `G5`, `G6`, and `G7` in Master Prompt 1 and are designated strictly as **DEVELOPMENT** datasets:
1. `wdbc` ($569 \times 30, K=2$)
2. `leukemia` (OpenML `did=1104`, $72 \times 7129, K=2$)
3. `colon` (OpenML `did=45087`, $62 \times 2000, K=2$)
4. `srbct` (OpenML `did=45101`, $83 \times 2308, K=4$)
5. `lung` (OpenML `did=45093`, $203 \times 12600, K=5$)
6. `synth_sparse_highdim` ($180 \times 500, K=4$)
7. `synth_batch_shift` ($240 \times 300, K=3$)
8. `synth_hetero_reliability` ($210 \times 200, K=3$)

### 1.2 Pre-Specified Held-Out Dataset Selection Rule (Task A1)
Held-out datasets are selected solely from catalog metadata (source, domain, $n$, $p$, $K$, license) **prior to downloading data matrices or executing any clustering algorithm**, following four deterministic eligibility rules:
1. **Zero Overlap / Non-Duplication:** Exclude all 8 development datasets, all alternative splits/versions of Golub Leukemia (`did=45090, 45091, 45092`), and duplicate studies of the same cohort (`did=1107 tumors_C` duplicates `did=45086 CNS`).
2. **Source & License:** Publicly accessible datasets from OpenML (`Public` license, verified parquet endpoint) plus deterministic project-generated controlled synthetic suites.
3. **Domain & Dimensionality Bounds:**
   - **Real High-Dimensional Biomedical / Omics ($p \ge 1000$, $n \in [50, 500]$, $K \in [2, 15]$):** Include **10** distinct non-overlapping cancer/proteomics/mass-spectrometry OpenML cohorts:
     1. `breast_vantveer` (OpenML `did=45085`, $n=97, p=24481, K=2$)
     2. `cns` (OpenML `did=45086`, $n=60, p=7129, K=2$)
     3. `dlbcl` (OpenML `did=45088`, $n=77, p=5469, K=2$)
     4. `gli` (OpenML `did=45089`, $n=85, p=22283, K=2$)
     5. `lymphoma3` (OpenML `did=45094`, $n=66, p=4026, K=3$)
     6. `mll` (OpenML `did=45097`, $n=72, p=12582, K=3$)
     7. `ovarian` (OpenML `did=45098`, $n=253, p=15154, K=2$)
     8. `prostate` (OpenML `did=45099`, $n=102, p=12600, K=2$)
     9. `smk` (OpenML `did=45100`, $n=187, p=19993, K=2$)
     10. `arcene` (OpenML `did=1458`, $n=200, p=10000, K=2$)
   - **Real Clinical / Moderate-Dimensional Biomedical ($p \in [15, 500]$, $n \in [50, 600]$, $K \in [2, 10]$):** Include **2** canonical UCI/OpenML clinical cohorts matching `wdbc`'s moderate-$p$ regime:
     11. `dermatology` (OpenML `did=35`, $n=366, p=34, K=6$)
     12. `parkinsons` (OpenML `did=1488`, $n=195, p=22, K=2$)
   - **Controlled Synthetic Suites (3 new regimes distinct from dev):**
     13. `synth_highdim_tnoise`: $n=200, p=600, K=4$, 45 informative features + heavy-tailed Student-$t$ ($\nu=3$) correlated & independent nuisance features.
     14. `synth_imbalanced_omics`: $n=205, p=400, K=4$, imbalanced cluster sizes $[100, 60, 30, 15]$, 40 informative features + Gaussian noise.
     15. `synth_nonlinear_manifold`: $n=210, p=250, K=3$, nonlinear radial/quadratic informative block ($30$ features) + $220$ isotropic noise features.
   - **Total Held-Out Count:** $n_{\text{held}} = 15$ datasets ($\ge 12$ required), yielding $n_{\text{comb}} = 8 + 15 = 23$ datasets ($\ge 20$ target).
4. **Identical Preprocessing:** Median imputation for missing values, removal of zero-variance features ($\text{std} \le 10^{-12}$), and `StandardScaler` standardization at load time (`data_v2/loader_v2.py`), identical to `data/download_and_prepare.py` and `data/loader.py`.
5. **External Real Batch-Confounded Benchmark (Part B3 & Part C1):** `bladderbatch` (Leek et al., 2010; `brentp/combat.py` plain-text mirror of `bladder-expr.txt` and `bladder-pheno.txt`: $n=57$, $p=22{,}283$, $5$ real processing batches, $3$ cancer/biopsy classes) is reserved exclusively for batch-deconfounding validation (B3/C1) so Part A remains purely unconfounded-selection evaluation.

---

## 2. Frozen Method Manifest (Part A & Existing Extensions)

All 23 original methods in `experiments/registry.py` (`configs/benchmark.yaml`: `n_partitions=24, pop_size=8, n_iters=6, lambdas=[0.40, 0.25, 0.25, 0.10], alpha_dissim=0.50`, seeds `[42..51]`) are **FROZEN** without modification. SHA-256 hashes recorded prior to held-out execution:

| SHA-256 (prefix 16) | File | Role |
| :--- | :--- | :--- |
| `c74dd77385e1d00b` | `configs/benchmark.yaml` | Benchmark hyperparameters & seeds |
| `7eb724238748855c` | `experiments/registry.py` | 23-method benchmark registry |
| `c1b493b0874fd6f8` | `src/base.py` | Unified `ClusteringMethod` API |
| `9b31ac94f1f05e1f` | `src/utils.py` | Consensus extraction & metrics |
| `eb3c960524d33d26` | `src/baselines/classical.py` | 7 classical baselines |
| `1b5c1679721328ee` | `src/baselines/literature.py` | 7 literature baselines |
| `85e5c4a474ed001b` | `src/nacc/base_clustering.py` | Noise-aware multi-view base clustering |
| `d4f32394a9253e27` | `src/nacc/consensus.py` | Error-aware & dissimilarity consensus |
| `53c8c2db74f9c735` | `src/nacc/feature_opt.py` | GA/PSO/Hybrid/Filter feature optimization |
| `eab45a183ad3f48f` | `src/nacc/perturbations.py` | 6-axis perturbation operators |
| `1a214cd3f011aee2` | `src/nacc/pipeline.py` | NACC pipeline (`V1`–`V6`) |
| `0b603e9447bd296c` | `src/nacc/reliability.py` | 5-axis reliability fingerprints |
| `e4e3853405d3bbc4` | `src/nacc/stability.py` | Sample stability & Core/Halo/Uncertain |
| `0b42b748ee408004` | `src/nacc/validation.py` | Downstream KNN/RF/SVM probes |
| `dc569b1f8b6108bf` | `src/improvements/adaptive_outlier_consensus.py` | Frozen G4+G9 extension |
| `ad04e30d72ee76c8` | `src/improvements/batch_deconfound.py` | Frozen G5 extension |
| `e782b5d925feed41` | `src/improvements/bootstrap_fingerprint.py` | Frozen G7 extension |
| `257c42c3d09f337a` | `src/improvements/pareto_feature_opt.py` | Frozen G6 extension |

---

## 3. Part A Experimental & Statistical Test Plan

1. **Benchmark Runs:** Run all 23 frozen methods across all 15 held-out datasets × 10 seeds `[42..51]` (`3,450` new runs) using identical metrics (`ARI, NMI, AMI, Purity, Silhouette, Davies-Bouldin, Dunn, KNN/RF/SVM downstream on first 3 seeds, runtime, seed-42 peak memory`) under **oracle $K$**.
2. **Perturbation Protocol (Justified Subset):** Run the 8 robustness methods across a pre-specified, balanced 6-dataset held-out subset (4 real omics spanning binary & multi-class + 1 clinical + 1 synthetic: `cns`, `mll`, `ovarian`, `prostate`, `dermatology`, `synth_highdim_tnoise`) × 6 perturbations × 4 levels `[0.0, 0.25, 0.50, 0.75]` × 3 seeds (`[42, 43, 44]`) = `3,456` robustness runs (matching dev's exact `6 × 6 × 4 × 3 × 8 = 3,456` design).
3. **Statistical Analysis & Multiple Comparisons:**
   - Report separately for: (a) Development (`n = 8`), (b) Held-out (`n = 15`), and (c) Combined (`n = 23`).
   - **Primary Unit of Analysis:** Per-dataset means ($n = 15$ held-out, $n = 23$ combined). Secondary run-level ($n = 150 / 230$) reported explicitly as non-independent.
   - **Omnibus:** Friedman test on ARI, NMI, and Silhouette across all 23 methods, plus Nemenyi post-hoc Critical Difference (CD).
   - **Pairwise Comparisons:** Two-sided paired Wilcoxon signed-rank tests on per-dataset ARI means comparing `NACC_V6_hybrid` vs. all 22 other methods (`m_pair = 22`), plus **Component-Level Ablation Family** (`m_abl = 7`: `V1->V2`, `V2->V3_hybrid`, `V3_hybrid->V4_hybrid`, `V4_hybrid->V5_hybrid`, `V5_hybrid->V6_hybrid`, `V3_hybrid->V6_hybrid`, plus `V6_hybrid` vs `V6_ga` and `V6_pso`, note `V6_ga` & `V6_pso` overlap `m_pair` so unique new tests are explicitly counted and Holm-corrected jointly across the entire Part A family `m_total`).
   - **Effect Sizes & Hierarchical/Random-Effect Models:** Paired mean difference $\Delta\text{ARI}$, Cliff's $\delta$, and paired Cohen's $d_z$ with 2,000-replicate dataset-level cluster/blocked bootstrap 95% CIs; plus random-intercept mixed-effects / variance-components estimate treating dataset as a random effect.
   - **Power Analysis:** Compute required dataset sample size $n_{80}$ for 80% statistical power at $\alpha = 0.05$ (unadjusted and Bonferroni/Holm-adjusted $\alpha / 22$) from observed paired standardized effect sizes $d_z$.

---

## 4. Preregistration Commitment for Parts B and C (Frozen Hashes Appended Prior to Held-Out Runs)

- **Part B (`NACC_Auto` Regime Selector):** Thresholds and diagnostics using only unlabeled $X$ will be designed and calibrated exclusively on the 8 development datasets (`wdbc..synth_hetero_reliability`) and dev perturbation regimes. Code and parameters will be **frozen and SHA-256 hashed in Section 5 below BEFORE evaluating on the 15 held-out datasets or new stress regimes / `bladderbatch`**.
- **Part C (`C1` Multi-Factor Batch, `C2` $K$-Estimation, `C3` Scalable Consensus, `C4` Bootstrap Coverage):** Each algorithm will be implemented, unit-tested, and calibrated without peeking at held-out clustering results, **frozen and SHA-256 hashed in Section 5 below BEFORE running held-out validation**.

---

## 5. Frozen Hashes for New v2 Methods *(Populated Before Held-Out Evaluation)*

**Freeze Timestamp:** 2026-12-03T15:02:00+05:30 — All Part B and Part C algorithms, parameters, and thresholds below were developed/calibrated strictly on the 8 development datasets (and pre-specified synthetic tests) and **frozen prior to any held-out evaluation**:

| SHA-256 (prefix 16) | File | Role & Key Frozen Parameters |
| :--- | :--- | :--- |
| `5f64ea73f2d9f579` | `src/extensions_v2/auto_nacc.py` | Part B `NACC_Auto` regime selector (`fz45>=0.040 & q95>=2.35` or `fz6>=0.030 & q975>=2.80`; `p>=250 & sil_lift_top35_bc>=0.14 & frac_bc_hi<=0.12`; G5 gate first) |
| `447e8fd6f76fa8ec` | `src/extensions_v2/multifactor_batch.py` | Part C1 `NACC_C1_MultiBatch` (`max_factors=5, subspace_gap>=1.95, pr>=0.60, ch_gain>=1.12, min_sil>=0.25`) |
| `c7d4f361cc598fcf` | `src/extensions_v2/k_estimation.py` | Part C2 `NACC_EstK` & 4 established $K$ estimators (`Silhouette, Gap, PAC, Eigengap`) |
| `1d45cc4f7abc82b2` | `src/extensions_v2/scalable_consensus.py` | Part C3 `NACC_Scalable` ($O(n)$ anchor-bipartite integration of $w_m, R_m$, Core/Halo) |
| `08c4173a86473d20` | `src/extensions_v2/coverage_bootstrap.py` | Part C4 `NACC_C4_BCaFP` (cluster-stratified refit BCa 95% intervals) |
| `9a16683b89605521` | `data_v2/synthetic_batch_v2.py` | Unseen multi-factor, block, and nonlinear batch generators |
| `d8d7fa5c4889e199` | `src/extensions_v2/__init__.py` | Package exports |
