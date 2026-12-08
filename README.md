# Noise-Aware Consensus Clustering (NACC): Reproducible Benchmark, Gap Analysis & Verified Extensions

A full end-to-end research implementation, literature benchmark, perturbation-robustness suite, gap verification audit, and experimental validation of **Noise-Aware Consensus Clustering (NACC)** for high-dimensional biomedical and perturbed datasets.

---

## 1. Repository Layout

- [`configs/benchmark.yaml`](configs/benchmark.yaml): Reproducible benchmark seeds (`42..51`), NACC defaults, and perturbation grids.
- [`data/`](data/README.md): Ingestion & standardization for 5 public biomedical datasets (`wdbc`, `leukemia`, `colon`, `srbct`, `lung`) and 3 controlled synthetic cohorts (`synth_sparse_highdim`, `synth_batch_shift`, `synth_hetero_reliability`).
- [`src/base.py`](src/base.py): Unified `ClusteringMethod` interface (`fit`, `predict_labels`, `get_reliability`).
- [`src/nacc/`](src/nacc/pipeline.py): NACC components (`perturbations`, `base_clustering`, `feature_opt`, `stability`, `consensus`, `reliability`, `validation`, `pipeline`) supporting `V1`–`V6` and `hybrid`/`ga`/`pso`/`filter`.
- [`src/newalgo/`](src/newalgo/specdual_ec.py): SHA-256 frozen `SpecDualEC` implementation (`specdual_ec.py`) and 9 standardized baselines (`baselines_v3.py`).
- [`src/baselines/`](src/baselines/classical.py): 7 classical methods (`KMeans`, `Hierarchical_Ward`, `Spectral`, `GMM`, `StdConsensus_EAC`, `Ensemble_CSPA`, `Ensemble_MCLA`) + 7 Phase 2 literature baselines (`Lit_LWEC_2018`, `Lit_SDGCA_2024`, `Lit_GPEC_2025`, `Lit_SCMax_2025`, `Lit_DIVI_2026`, `Lit_GMM3WD_2026`, `Lit_SPEC_2026`).
- [`src/improvements/`](src/improvements/__init__.py): Phase 8 gap-driven extensions (`NACC_G6_Pareto`, `NACC_G5_BatchDeconfound`, `NACC_G4_AdaptiveOutlier`, `NACC_G7_BootstrapFP`).
- [`experiments/`](experiments/run_benchmarks.py): MP1 benchmark/diagnostic runners plus 60-dataset external benchmark & reporting suite (`run_external_60ds.py`, `make_external_60ds_report.py`, `export_external_60ds_pdf.py`).
- [`literature/`](literature/review.md): `74` verified papers (`61` from Phases 2–7 + `13` from Part C; `papers.csv`, `bibliography.bib`, `review.md`).
- [`gaps/`](gaps/ranking.md): Verified gap candidates (`candidates.md`), external search log (`verification_log.md`), and weighted ranking (`ranking.md`).
- [`docs/`](docs/nacc_spec.md): Specification & design decisions `D1`–`D13` (`nacc_spec.md`), `dataset_cards.md`, `method_cards.md`, `module_guide.md`, [`external_60ds_benchmark.md`](docs/external_60ds_benchmark.md), `implementation_plan.md`, `limitations.md`.
- [`results/`](results/tables/overall_method_ranks.csv) & [`reports/`](reports/final_report.md): MP1 artifacts, phase reports, unified `final_report.md`, plus 60-dataset external benchmark outputs (`results/external_60ds_*`, `results/figures_60ds/`, [`reports/external_60ds_technical_briefing.pdf`](reports/external_60ds_technical_briefing.pdf)).
- `data_v2/`, `src/extensions_v2/`, `experiments_v2/`, `results_v2/`, `reports_v2/`, `gaps_v2/`: Held-out & Open-Gap (`v2`) extensions detailed in Section 4 below.
- `data_v3/`, `experiments_v3/`, `results_v3/`, `reports_v3/`, `gaps_v3/`, `docs_v3/`: Prospective 19-cohort `SpecDual-EC` (`v3`) validation detailed in Section 5 below.

---

## 2. Quickstart & Reproduction

```powershell
# 1. Verify tests (60 tests; disable third-party pytest autoload on restricted Windows hosts)
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; python -m pytest tests/ -q

# 2. Download & prepare datasets (optional: processed files already built cleanly)
python data/download_and_prepare.py

# 3. Full development reproduction script (Phases 1-9)
powershell -ExecutionPolicy Bypass -File scripts/reproduce_all.ps1
```

Python `3.11.0`, `numpy 2.4.6`, `scipy 1.17.1`, `pandas 3.0.1`, `scikit-learn 1.9.0`, `matplotlib 3.11.2`, `pyyaml 6.0.3`, `pyarrow 20.0.0`, `certifi 2026.06.17`, and `pytest 9.1.1` are pinned in [requirements.txt](requirements.txt), [environment.yml](environment.yml), and [Dockerfile](Dockerfile). See [reports/deviations.md](reports/deviations.md) and [reports_v2/deviations.md](reports_v2/deviations.md) for Windows fallback notes.

---

## 3. Verified Headline Findings (`n = 8` Dev vs. `n = 15` Held-Out & `n = 23` Combined)

- **Main Benchmark Generalization (`5,290` combined runs: `1,840` dev + `3,450` held-out):** On the `8` development datasets (`10` seeds), `NACC_V6_hybrid` ranked #1 (`6.375` avg rank; mean ARI `0.395`, mean NMI `0.434`, `4.04s`; Friedman ARI `χ² = 42.49, p = 0.00545`, significant baseline contrasts at non-independent run level $p_{\text{Holm}} \le 0.00424$ at `n = 80`, though `p_Holm >= 0.1719` at `n = 8` datasets). **However, NACC's ranking advantage on the `8` development datasets did NOT generalize to the `15` held-out datasets (`Friedman p = 0.2350` held-out; combined `n = 23` `p = 0.9038`):** on held-out sets under oracle `K`, `NACC_V6_hybrid` dropped to `11th/23` (`0.2014` ARI, rank `12.30`) behind `Spectral` (`0.2637`, rank `7.30`), `Hierarchical_Ward`/`Lit_SCMax_2025` (`0.2498`), `NACC_V6_filter` (`0.2313`), and `Lit_GMM3WD_2026` (`0.2264`), and zero baseline comparisons survive Holm correction at `n = 23` (`p_Holm = 1.000`). Across all `23` cohorts, **only the `V6`-vs-`V4` weighted-consensus step (`w_m + D_H`) survived Holm correction** (`ΔARI = +0.0139`, `p_raw = 0.000295`, `p_Holm27 = 0.00796`). Suggesting `NACC_V6_filter` (`0.2711` combined ARI, `0.3315` NMI) instead of `V6_hybrid` is **exploratory** because it was chosen post-hoc after seeing held-out results.
- **Perturbation Curves (`3,456` dev + `3,456` held-out runs):** `NACC_V6_hybrid` led overall robustness AUC on dev (`0.2899` vs `Lit_GMM3WD_2026` `0.2663`) while exposing **outlier isolation collapse (`0.1128` AUC)** and the **Stability–Confounding Paradox** (`mean_stability` rises `0.748 -> 0.878` as ARI collapses under structured confounding). On the `6`-dataset held-out perturbation suite, `Lit_GMM3WD_2026` (`0.1856` AUC), `StdConsensus_EAC` (`0.1747`), and `Lit_SDGCA_2024` (`0.1716`) outperformed `NACC_V6_hybrid` (`0.1511`).
- **Gap Extensions (`NACC_G4`, `NACC_G5`, `NACC_G6`, `NACC_G7`):**
  - `NACC_G7_BootstrapFP` (**supported strictly as a descriptive within-sample CI**) adds 200-replicate paired bootstrap 95% CIs (`mean width = 0.1016` dev; disjoint in `4/5` dev and `6/6` held-out cohorts), **not** frequentist population CIs (`62.8%` MC coverage in `C4`, vs `95.6%` for `Refit_Percentile`).
  - `NACC_G6_Pareto`, `NACC_G5_BatchDeconfound`, and `NACC_G4_AdaptiveOutlier` (**partially supported**) resolve their target synthetic modes (`synth_sparse_highdim`: `0.066 -> 1.000`; `synth_batch_shift`: `0.160 -> 1.000`, `p_run = 0.0394`; `outliers` stress: `0.042 -> 0.375`, $p = 3.13 \times 10^{-12}$) with documented clean/multi-factor trade-offs ([improvements_ledger_v2.csv](reports_v2/improvements_ledger_v2.csv)).

See [reports/final_report.md](reports/final_report.md) and [CITATION.cff](CITATION.cff).


---

## 4. Master Prompt 2 Additions (v2 Held-Out Re-Validation & Open Gaps)

All original Master Prompt 1 files and `results/` are preserved unchanged. Master Prompt 2 additions live strictly in dedicated `*_v2` directories:

- `data_v2/`: `15` preregistered held-out datasets (`breast_vantveer`, `cns`, `dlbcl`, `gli`, `lymphoma3`, `mll`, `ovarian`, `prostate`, `smk`, `arcene`, `dermatology`, `parkinsons`, `synth_highdim_tnoise`, `synth_imbalanced_omics`, `synth_nonlinear_manifold`), `bladderbatch` (`57 × 22,283`, 5 batches), `synthetic_batch_v2.py`, `datasets_v2.csv`, `dataset_cards_v2.md`.
- `src/extensions_v2/`: Frozen (`SHA-256` hashed in `reports_v2/prereg.md`) implementations: `NACC_Auto` (`auto_nacc.py`), `NACC_C1_MultiBatch` (`multifactor_batch.py`), `NACC_EstK` (`k_estimation.py`), `NACC_Scalable` (`scalable_consensus.py`), and `NACC_C4_BCaFP` (`coverage_bootstrap.py`).
- `experiments_v2/`: `run_part_a.py`, `run_part_b.py`, `run_part_c.py`, and `verify_results_integrity_v2.py`.
- `results_v2/`, `reports_v2/`, `gaps_v2/`: Held-out & combined CSVs/JSONs/figures, preregistration (`prereg.md`), `part_a_statistical_strengthening.md`, `part_b_extensions_revalidation.md`, `part_c_open_gaps.md`, `conclusion_v2.md`, `deviations.md`, `improvements_ledger_v2.csv`, and literature audit (`verification_log.md`, `ranking_v2.md`).

### Reproducing Parts A–C (One-Command Scripts)

Pin single-threaded BLAS (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`) before invoking multi-worker scripts, and run `pytest` with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` on Windows hosts with restricted plugin policies:

```powershell
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:NUMEXPR_NUM_THREADS="1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; python -m pytest tests/ -q

# Part A (~70 min total at 12-16 workers: 3,450 held-out runs + 3,456 perturbation runs + n=23 stats)
python -u experiments_v2/run_part_a.py

# Part B (~14 min at 12 workers: NACC_Auto held-out clean, stress, unseen stress, bladderbatch)
python -u experiments_v2/run_part_b.py --workers 12

# Part C (~10.5 min at 12 workers: C1 multi-factor batch, C2 Est-K, C3 n=20k scaling, C4 MC coverage)
python -u experiments_v2/run_part_c.py --workers 12

# Verify integrity & export PDFs
python -u experiments/verify_results_integrity.py
python -u experiments_v2/verify_results_integrity_v2.py
python -u scripts/export_reports_pdf.py
```

### Revised Headline Findings (`n = 23` Combined Cohort)

1. **Conclusion Point 1 (`not_supported` overall; `partially_supported` for `w_m + D_H`):** Held-out (`n = 15`, `3,450` runs, oracle `K`) confirmed that NACC's `8`-dataset ranking advantage did **not** generalize (`NACC_V6_hybrid` `0.2014` ARI vs `Spectral 0.2637`; Friedman `p = 0.2350` held-out; combined `p = 0.9038`). Across `n = 23`, **only the `V6`-vs-`V4` weighted-consensus step (`w_m + D_H`, `+0.0139`, `p_Holm27 = 0.0080`)** survived Holm correction; `NACC_V6_filter` (`0.2711` combined ARI, `0.3315` NMI) is noted purely as an **exploratory recommendation** chosen post-hoc after seeing held-out results.
2. **Conclusion Point 4 (`NACC_Auto`, `G4–G7`):** `NACC_Auto` (`partially_supported`) kept `10/15` clean held-out cohorts untouched (`+0.0767` ARI overall) and hit `100%` of outlier cohorts (`+0.2143`), but missed `85.2%` of structured batch cohorts.
3. **Open Gaps (`C1`–`C4`):** `NACC_C1_MultiBatch` fixes unseen synthetic multi-factor/block batches (`0.998`/`1.000` ARI) but misses real `bladderbatch` (`0.308`); `NACC_EstK` preserves NMI (`0.295`) without oracle `K` while trailing `Silhouette` on exact `K` (`26.1%` vs `47.8%`); `NACC_Scalable` reaches `n = 20,000` in `14.18s` / `1.51 GB`; and Monte Carlo auditing (`C4`) proves fixed-fit `G7` is strictly descriptive (`62.8%` population coverage), whereas `Refit_Percentile` restores nominal `95.6%` coverage.


---

## 5. Master Prompt 3 Additions (`SpecDual-EC` Redesign & Prospective 19-Cohort Validation)

All prior MP1 & MP2 assets remain untouched. Master Prompt 3 outputs reside cleanly in `src/newalgo/`, `data_v3/`, `experiments_v3/`, `results_v3/`, `reports_v3/`, `gaps_v3/`, and `docs_v3/`:

- **Method (`src/newalgo/specdual_ec.py`, `docs_v3/algorithm_card.md`):** Diagnosed that old NACC's `F(W)` wrapper fitness anti-correlated with true ARI on losing omics (`mean Spearman = -0.113`) while unweighted `sc3_bulk` failed estimated `K` (`|err| = 6.783`) and diluted gene arrays (`lung`, `srbct`). Designed and SHA-256 froze **`SpecDual-EC`** (Config `C4`, selected strictly via unlabeled stability `0.6881` in `reports_v3/prereg.md`).
- **Prospective Held-Out Evaluation (`19` Brand-New Cohorts, `4,940` Primary Runs, `reports_v3/final_report_v3.md`):**
  - **Oracle `K` (`Friedman p = 8.42e-06`):** `specdual_ec` (`0.5634` ARI, #1 mean rank `5.58`) outperformed all 9 baselines (`safe_hc 0.5549`, `sc3_bulk 0.5183`, `agglomerative 0.4794`, `kmeans 0.4706`, `spectral 0.3391`), clearing `p_holm_9 < 0.01` vs `hdbscan`, `cohirf`, and `spectral`.
  - **Estimated `K` (`Friedman p = 8.96e-11`):** `specdual_ec` held **`0.5695` ARI** (`|err| = 1.379`), significantly `better` (`p_holm_9 < 0.01`) than `sc3_bulk` (`0.2340`), `gmm` (`0.2224`), `cohirf`, and `hdbscan`, and ~2.9x faster than `safe_hc` (`7.41s` vs `21.62s`); across combined `n = 42`, `specdual_ec` is Holm-significantly `better` than `8/9` baselines under Estimated `K`.
  - **Honest Ablation Finding:** Non-Euclidean multi-metric diversity (`+0.092` Oracle / `+0.060` Est-`K`) and MAD+dispersion screening (`+0.042` / `+0.046`) drive held-out gains, whereas extra `w_m + D_H` weighting is equivalent/null relative to simpler uniform consensus (`specdual_uniform`: `0.5676` Oracle / `0.5812` Est-`K`).

```powershell
# Quick hash-lock, unit test, and full MP1/MP2/MP3 integrity verification
$env:OMP_NUM_THREADS="1"; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
python -u experiments_v3/run_all.py --quick
```

---

## 6. External 60-Dataset Benchmark & $O(n)$ Landmark Validation

Evaluated without silent skipping across all **`60` datasets** (`47` real cohorts: `30` High-D Omics $p > n$, `12` Clinical/UCI Tabular, `5` Large-$N \ge 10\text{k}$; plus `13` synthetic cohorts) under strict unlabeled preprocessing and post-hoc ARI/NMI evaluation ([docs/external_60ds_benchmark.md](docs/external_60ds_benchmark.md)).

- **Exact vs. Landmark Protocol (`5,190` logged runs):**
  - All **`54` cohorts with $n \le 3{,}000$** ran the **exact unmodified algorithms** (`used_landmark_wrapper=False`).
  - Strictly when **$n > 3{,}000$** (`6` cohorts: `thyroid_ann`, `har`, `dry_bean`, `cifar10`, `covertype`, `unsw_nb15`), quadratic $O(n^2)/O(n^3)$ methods activated a seed-matched uniform Landmark wrapper ($m = 1{,}500$ landmarks, chunked nearest-centroid assignment, `258` runs with `used_landmark_wrapper=True`), keeping `src/newalgo/specdual_ec.py` SHA-256 unchanged while native $O(n)$ methods (`kmeans`, `gmm`, `cohirf`, `hdbscan`) ran on full $N$.
  - **Completion Counts (`status == 'ok'`):** **`60/60` (`173/173` runs)** for **`16/17` methods under `fixed_k`** and **`11/13` methods under `unknown_k`** (`0` `memory_limit`, `0` `error`, `174` `hdbscan` `all_noise`, `14` `timeout` on $\ge 60\text{k}$ `hdbscan` / `2.28M`-row `gmm unknown_k`).
- **Headline Cross-Cohort Results (ITC Scoring):**
  - **Overall Ranking:** Friedman omnibus rejects equal performance in `fixed_k` ($\chi^2 = 118.24, p = 1.20\times 10^{-17}$) and `unknown_k` ($\chi^2 = 168.67, p = 8.92\times 10^{-30}$). Under `unknown_k`, `specdual_ec` achieves the highest cross-cohort Mean ARI (**`0.4298`**, `#2` rank `4.98` behind `specdual_uniform` at `4.81` / `0.4239`), ranks **`#1` on High-D Omics (`0.3785` ARI, rank `4.77`)**, beats `6/12` baselines at $p_{\text{Holm}} < 0.05$, and runs in **`1.16s` median time** (`fixed_k`, `5.5x` faster than `NACC_V6_hybrid`).
- **Artifacts & Reproduction:**
  - Protocol Specification: [`docs/external_60ds_benchmark.md`](docs/external_60ds_benchmark.md)
  - Markdown Comparison & Wilcoxon-Holm Tables: [`results/external_60ds_comparison.md`](results/external_60ds_comparison.md)
  - 5-Page Technical Briefing PDF: [`reports/external_60ds_technical_briefing.pdf`](reports/external_60ds_technical_briefing.pdf)

```powershell
# Regenerate comparison markdown & 5-page PDF briefing from logged runs
python -u experiments/make_external_60ds_report.py
python -u experiments/export_external_60ds_pdf.py
```
