# Phase 3 Report: Datasets Selection & Preprocessing

**Date:** 2026-12-02  
**Deliverables Produced:**
- [data/datasets.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/datasets.csv) (dataset catalog with sources, licenses, shapes, preprocessing, and rationale)
- [data/README.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/README.md) (reproduction guide, verified statistics, and selection justification)
- [data/download_and_prepare.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/download_and_prepare.py) (deterministic download, cleaning, and verification runner)
- [data/synthetic.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/synthetic.py) (3 seeded controllable synthetic generators)
- [data/loader.py](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/loader.py) (unified loader with `StandardScaler` and optional variance cap)
- [data/dataset_summary.json](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/dataset_summary.json) (executed verification summary)

---

## 1. Executed Dataset Verification Results

Executed `python data/download_and_prepare.py` and verified `data.loader.load_dataset` on all **8 datasets**:

| Dataset | Type | $n$ | $p$ | $K$ | $p/n$ | Missing / Constant Removed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `wdbc` | Real biomedical (UCI / sklearn) | 569 | 30 | 2 | 0.05 | 0 / 0 |
| `leukemia` | Real microarray (OpenML `did=1104`) | 72 | 7,129 | 2 | 99.01 | 0 / 0 |
| `colon` | Real microarray (OpenML `did=45087`) | 62 | 2,000 | 2 | 32.26 | 0 / 0 |
| `srbct` | Real microarray (OpenML `did=45101`) | 83 | 2,308 | 4 | 27.81 | 0 / 0 |
| `lung` | Real microarray (OpenML `did=45093`) | 203 | 12,600 | 5 | 62.07 | 0 / 0 |
| `synth_sparse_highdim` | Synthetic sparse signal (`seed=42`) | 180 | 500 | 4 | 2.78 | 0 / 0 |
| `synth_batch_shift` | Synthetic batch shift (`seed=43`) | 240 | 300 | 3 | 1.25 | 0 / 0 |
| `synth_hetero_reliability` | Synthetic hetero reliability (`seed=44`) | 210 | 200 | 3 | 0.95 | 0 / 0 |

---

## 2. Verified vs. Unverified & Technical Notes

- **Verified:** All 8 datasets were downloaded/generated, parsed, cleaned, saved to `data/processed/*.npz`, and verified via `load_dataset` (exact shapes, class counts, and post-standardization zero mean confirmed).
- **Environment & Ingestion Note:** Direct ARFF downloads for `leukemia` (`did=1104`) hit a trailing-space nominal header quirk (`'ALL '`) in `scipy.io.arff`, and newer OpenML datasets (`did > 45000`) use OpenML's Parquet distribution reliably via `pyarrow`. Using OpenML's official `parquet_url` endpoints with `certifi`-verified TLS solved both cleanly and reproducibly.
- **Uninstalled Optional Libraries:** `seaborn` and `openml` Python packages are not installed (`pip.exe` is restricted by host policy), so standard `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, and `urllib` + `certifi` are used natively.

---

## 3. Checkpoint / Request for Approval

Phase 3 is complete. Please review [data/datasets.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/datasets.csv), [data/README.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/README.md), and [reports/phase3_report.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/reports/phase3_report.md), and confirm if I may proceed to **Phase 4: Method Implementations & Unit Tests** (implementing classical baselines, Phase 2 literature baselines, NACC ablations V1–V6, and GA/PSO feature-selection comparators under a unified API with pytest unit tests).
