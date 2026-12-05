# Phase 5 Preregistration & SHA-256 Code Freeze (`reports_v3/prereg.md`)

**Freeze Timestamp:** 2026-12-05T00:31:20+05:30  
**Status:** FROZEN BEFORE ANY HELD-OUT DATA ACQUISITION OR EVALUATION  
**Verification Test:** `tests/test_prereg_v3_hashes.py` (fails CI/pytest if any frozen file hash changes after this timestamp).

---

## 1. Frozen Algorithm, Hyperparameters & Unlabeled Tuning Rule

No parameter, threshold, linkage rule, feature weight, or code line may change after this freeze.

- **Frozen Primary Method:** `SpecDualEC` (`specdual_ec` in `src/newalgo/specdual_ec.py`)
- **Frozen Ablations (3):** `specdual_noscreen`, `specdual_uniform`, `specdual_euconly`
- **Frozen Hyperparameters (Selected strictly via Phase 4 unlabeled config `C4`):**
  - `screen_gamma = 0.8`
  - `alpha_dissim = 0.30`
  - `beta_weight = 1.5` (with `0.70 * softmax + 0.30 / M` reliability weight mix)
  - `knn_k_frac = 0.06`
  - `top_spear_cap = 1500`
  - `consensus_linkage = "average"`
  - `k_max = min(10, n - 1)` for `n_clusters=None` (estimated `K`) across all methods.
- **Unlabeled Hyperparameter Rule:** Locked prior to held-out access; zero dataset-specific retuning or re-selection permitted on held-out cohorts.

### SHA-256 Code Hashes (Computed Prior to Held-Out Data Download)

| Frozen File | SHA-256 Digest |
| :--- | :--- |
| `src/newalgo/__init__.py` | `3da9eab138d64373f0e3e95d613955245f56c2eedce84ea994b27ba506aa8b87` |
| `src/newalgo/specdual_ec.py` | `327a0cbc8b93ab39d3a079974f8063aca55e2c440cd45b5079f0fb0cf0792477` |
| `src/newalgo/baselines_v3.py` | `01331e15a242b04afcec8bc82223fca74bac96314be9d77bcf592287c818b523` |
| `src/base.py` | `c1b493b0874fd6f8a5bea79814d6a70d20a25668b0e297db9be0f97c1317c479` |
| `src/utils.py` | `9b31ac94f1f05e1f3279759c70c6416e582114c98fab2a154f4c69fb26cdcd0a` |

---

## 2. Held-Out Dataset Selection Rule (Locked Before Matrix Ingestion)

1. **Zero Overlap Rule:** Exclude ALL 24 datasets previously used in Master Prompts 1 & 2 (`wdbc, leukemia, colon, srbct, lung, breast_vantveer, cns, dlbcl, gli, lymphoma3, mll, ovarian, prostate, smk, arcene, dermatology, parkinsons, bladderbatch`, plus the 6 `synth_*` MP1/MP2 suites).
2. **Inclusion Criteria (Applied from OpenML Metadata Only, Before Downloading Matrices):**
   - Publicly accessible via OpenML Parquet mirror (`parquet_url` active, verified prior to Phase 5), biomedical/omics/molecular/clinical domain, numeric tabular matrices with supervised ground-truth discrete class column, `K in [2, 10]`, `50 <= n <= 1,200`, `p >= 7`, no missing target labels, and deterministic missing-feature handling (drop >50%-missing columns, median impute remainder, drop zero-variance columns, standardize to zero mean & unit variance via `StandardScaler` identically for every method).
   - Paired with **4 brand-new controlled synthetic suites** covering sparse subspaces, Student-t heavy tails with multiplicative norm scaling, multi-class imbalance, and non-linear embedded manifolds (distinct seeds/generators from MP1/MP2).
   - No dataset may be excluded after observing any clustering output. If an OpenML dataset fails technical ingestion (corrupted target or < 2 valid classes after preprocessing), log the reason transparently; target `N >= 15` (preregistered pool of `19` datasets below).

### Preregistered Held-Out Pool (`19` Brand-New Cohorts = `15` Real OpenML + `4` Synthetic)

| Held-Out ID | Source / OpenML ID | Domain | Metadata `(n, p, K)` / Design |
| :--- | :--- | :--- | :--- |
| `lymphoma9` | OpenML `45095` | Lymphoma gene expression | `(96, 4027, 9)` |
| `mice_protein` | OpenML `40966` | Mouse cortex protein expression | `(1080, 82, 8)` |
| `chemo_taxane` | OpenML `1085` | Breast cancer anthracycline/taxane chemo | `(159, 61360, 2)` |
| `ap_colon_lung` | OpenML `1126` | GEMLeR Colon vs Lung gene array | `(412, 10936, 2)` |
| `ap_ovary_lung` | OpenML `1140` | GEMLeR Ovary vs Lung gene array | `(324, 10937, 2)` |
| `ap_ovary_kidney` | OpenML `1149` | GEMLeR Ovary vs Kidney gene array | `(458, 10936, 2)` |
| `ap_prostate_ovary` | OpenML `1152` | GEMLeR Prostate vs Ovary gene array | `(267, 10936, 2)` |
| `ap_prostate_lung` | OpenML `1155` | GEMLeR Prostate vs Lung gene array | `(195, 10936, 2)` |
| `ap_lung_kidney` | OpenML `1163` | GEMLeR Lung vs Kidney gene array | `(386, 10936, 2)` |
| `ap_breast_prostate` | OpenML `1122` | GEMLeR Breast vs Prostate gene array | `(413, 10936, 2)` |
| `ap_breast_kidney` | OpenML `1158` | GEMLeR Breast vs Kidney gene array | `(604, 10936, 2)` |
| `lung_gse31210` | OpenML `1412` | Lung adenocarcinoma clinical/biomarker | `(226, 24, 2)` |
| `ecoli` | OpenML `39` | Protein localization sites | `(336, 8, 8)` |
| `qsar_biodeg` | OpenML `1494` | Molecular biodegradability | `(1055, 42, 2)` |
| `mol_promoters` | OpenML `164` | Bacterial DNA promoter sequence | `(106, 58, 2)` |
| `synth_v3_sparse` | Controlled Synthetic | Ultra-sparse informative genes (`36 / 1200`) | `(220, 1200, 4)` |
| `synth_v3_heavytail` | Controlled Synthetic | Student-t (`df=2.0`) + norm scaling `U(0.3, 3.0)` | `(210, 700, 3)` |
| `synth_v3_imbalanced` | Controlled Synthetic | 6:1 imbalanced multi-subtype (`[90,60,45,30,15]`) | `(240, 500, 5)` |
| `synth_v3_nonlinear` | Controlled Synthetic | Nonlinear radial/trigonometric manifold + noise | `(200, 120, 3)` |

*(Pre-specified held-out robustness subset of 6 datasets: `lymphoma9`, `chemo_taxane`, `mice_protein`, `ap_colon_lung`, `synth_v3_heavytail`, `synth_v3_sparse`.)*

---

## 3. Fairness, Metrics, Statistical Plan & Verdict Criteria

- **Comparators (`13` Methods):** `specdual_ec` + 3 ablations (`specdual_noscreen`, `specdual_uniform`, `specdual_euconly`) + all 9 Phase 1 baselines (`sc3_bulk`, `safe_hc`, `spectral`, `agglomerative`, `gmm`, `monti_cc`, `kmeans`, `cohirf`, `hdbscan`).
- **Execution Protocol:** Identical standardized `X`, identical seeds `42..51` (`10` seeds), evaluated under **both Oracle `K` and Estimated `K`** (`n_clusters=None`, `k_max = min(10, n-1)`), logging ARI, NMI, AMI, Purity, Silhouette, Davies-Bouldin, Dunn, `k_found`, `noise_frac`, `runtime_sec`, seed-`42` peak memory (`tracemalloc`), downstream 5-fold CV classifier consistency (`KNN-5`, `RandomForest`, `LinearSVM` on first 3 seeds), and held-out perturbation curves (`6` perturbations × `4` levels `[0.0, 0.25, 0.50, 0.75]` × `3` seeds).
- **Primary Inference (`n = N_heldout` dataset means):**
  - Separate **Friedman omnibus tests** for Oracle `K` and Estimated `K` (`alpha = 0.05`).
  - **Nemenyi Critical Distance (`CD`)** + paired two-sided **Wilcoxon signed-rank** tests comparing `specdual_ec` vs each of the 9 baselines (`m = 9` per K-mode; also full `m = 24` family across Oracle + Est-K including all 12 comparators), adjusted by **Holm-Bonferroni** (`p_holm_9` and `p_holm_24` reported explicitly alongside `m`).
  - **Bootstrap 95% CIs (`2,000` resamples)** for paired mean ARI differences, paired Cohen's `d_z`, Cliff's `d`, **mixed-effects / cluster-blocked bootstrap** across `(dataset, seed)` observations, and statistical power curves (`d_z = 0.50, 0.80`).
- **Formal Verdict Rule (`specdual_ec` vs each baseline `b` on Held-Out Oracle ARI & Est-K ARI):**
  - **`better`:** Mean held-out ARI > baseline `b` AND `p_holm_9 < 0.05`.
  - **`worse`:** Mean held-out ARI < baseline `b` AND `p_holm_9 < 0.05`.
  - **`equivalent / inconclusive`:** `p_holm_9 >= 0.05` (distinguishing practical equivalence `|diff| < 0.015` from unpowered directional gain/loss).
