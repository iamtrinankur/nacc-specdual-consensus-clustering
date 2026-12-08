# External 60-Dataset Benchmark & $O(n)$ Landmark Validation

Documentation for the external 60-cohort evaluation suite built on `DMSC_GLS_Datasets.zip` (extracted locally into `./external_datasets/`, excluded from Git tracking via `.gitignore`).

---

## 1. Benchmark Suite Overview

- **Cohorts (`60` total):** `47` real biomedical, UCI, vision, sensor, and network datasets (`30` High-D Omics $p > n$, `12` Clinical/UCI Tabular $n < 10{,}000$, `5` Large-$N \ge 10{,}000$) plus `13` controlled synthetic cohorts.
- **Evaluated Methods (`17` total):**
  - **Primary Algorithm (`src/newalgo/specdual_ec.py`, SHA-256 frozen):** `specdual_ec` (`SpecDualEC(variant='full')`) + 3 matched ablations (`specdual_uniform`, `specdual_noscreen`, `specdual_euconly`).
  - **MP3 Baselines (`src/newalgo/baselines_v3.py`, SHA-256 frozen):** `sc3_bulk`, `gmm`, `agglomerative`, `kmeans`, `monti_cc`, `safe_hc`, `spectral`, `cohirf`, `hdbscan`.
  - **Legacy NACC & Scalable Comparators (`src/nacc/pipeline.py`, `src/extensions_v2/`):** `NACC_V6_filter`, `NACC_V6_hybrid`, `NACC_Auto`, `NACC_Scalable` (`fixed_k` regime).
- **Zero-Label-Leakage Guarantee:** `preprocess_features()` applies unlabeled median imputation (`SimpleImputer`), constant/near-constant column pruning (`std > 1e-12`), and `StandardScaler` on `X` only; `y_true` from `labels.csv` is used strictly post-hoc for `ARI`, `NMI`, and `k_abs_err`.

---

## 2. Exact vs. $O(n)$ Landmark / Out-of-Sample Protocol

To maintain `100%` exact execution where $O(n^2)$ / $O(n^3)$ affinity matrices fit in `15.6 GB` RAM while scaling cleanly to $2.28\text{M}$ rows without modifying frozen `src/newalgo/specdual_ec.py`:

| Cohort Size Regime | Quadratic Methods (`specdual_*`, `sc3_bulk`, `safe_hc`, `monti_cc`, `spectral`, `agglomerative`, `NACC_V6_*`, `NACC_Auto`, and `NACC_Scalable` when $n > 15\text{k}$) | Native $O(n)$ Methods (`kmeans`, `gmm`, `cohirf`, `hdbscan`) |
| :--- | :--- | :--- |
| **$n \le 3{,}000$ (`54` datasets)** | **Exact frozen algorithm** on full $X$ (`used_landmark_wrapper=False`) | Exact on full $X$ |
| **$n > 3{,}000$ (`6` datasets: `thyroid_ann`, `har`, `dry_bean`, `cifar10`, `covertype`, `unsw_nb15`)** | Seed-matched uniform random landmarks $m = 1{,}500$; exact fit on landmarks in standardized feature space; chunked (`50,000`-row batches) nearest Euclidean centroid assignment to all $N$ samples (`used_landmark_wrapper=True, landmark_m=1500`) | Full $N$ fit (`unknown_k` Silhouette for `kmeans` & `cohirf` evaluated on fixed `2,000`-sample subsample when $n > 3{,}000$) |

---

## 3. Execution Configuration & Output Schema

- **BLAS & Worker Controls:** `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`; `workers=3` for $n < 1{,}700$ (`3` seeds: `42..44`), sequential isolated subprocesses (`workers=1`, `720s` timeout / `240s` `hdbscan` on $n \ge 50\text{k}$, `5,400 MB` RSS cap) for $n \ge 1{,}700$ (`2` seeds: `42..43`).
- **Artifacts:**
  - Runner: [`experiments/run_external_60ds.py`](../experiments/run_external_60ds.py)
  - Report Builder: [`experiments/make_external_60ds_report.py`](../experiments/make_external_60ds_report.py) $\rightarrow$ [`results/external_60ds_comparison.md`](../results/external_60ds_comparison.md)
  - PDF & Figure Exporter: [`experiments/export_external_60ds_pdf.py`](../experiments/export_external_60ds_pdf.py) $\rightarrow$ [`reports/external_60ds_technical_briefing.pdf`](../reports/external_60ds_technical_briefing.pdf) + [`results/figures_60ds/`](../results/figures_60ds/)
  - Raw Results (`5,190` rows $\times$ `23` columns): [`results/external_60ds_raw.csv`](../results/external_60ds_raw.csv) and [`results/external_60ds_telemetry.json`](../results/external_60ds_telemetry.json)

---

## 4. Intent-to-Cluster (ITC) Statistical Protocol & Re-Generation

All `5,190` runs are audited without omitting boundary outcomes (`5,002 ok`, `174 all_noise`, `0 memory_limit`, `14 timeout`, `0 error`). Non-completed runs (`status != 'ok'`) receive `ARI = 0, NMI = 0` under ITC scoring, weighted equally (`1/60`) per dataset before applying Friedman omnibus tests and paired two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction.

```powershell
# Re-run report & PDF generation from results/external_60ds_raw.csv
python -u experiments/make_external_60ds_report.py
python -u experiments/export_external_60ds_pdf.py

# Verify 60/60 unit tests & v3 SHA-256 frozen hashes
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"; python -m pytest tests/ -q
python -u experiments_v3/verify_results_integrity_v3.py
```
