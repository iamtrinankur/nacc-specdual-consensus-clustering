# NACC Benchmark Datasets (`data/`)

This directory contains dataset generation, ingestion, standardization, and loading utilities for all 8 benchmark cohorts (5 public biomedical/microarray datasets + 3 controlled synthetic cohorts). Full per-cohort descriptions and ground-truth class counts are documented in [docs/dataset_cards.md](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/docs/dataset_cards.md) and indexed in [data/datasets.csv](file:///c:/Users/trina/Downloads/FINAL%20YEAR%20PROJECT/data/datasets.csv).

## Dataset Overview

| Name | Source | Samples ($n$) | Features ($p$) | Classes ($K$) | Preprocessing |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `wdbc` | UCI / `sklearn.datasets.load_breast_cancer` | 569 | 30 | 2 | Median impute (`0` missing), variance check (`0` removed), `StandardScaler` |
| `leukemia` | OpenML `did=1104` (Golub et al., 1999) | 72 | 7,129 | 2 | Parquet download (`certifi`), label encode, `0` missing, `StandardScaler` |
| `colon` | OpenML `did=45087` (Alon et al., 1999) | 62 | 2,000 | 2 | Parquet download, label encode, `0` missing, `StandardScaler` |
| `srbct` | OpenML `did=45101` (Khan et al., 2001) | 83 | 2,308 | 4 | Parquet download, label encode, `0` missing, `StandardScaler` |
| `lung` | OpenML `did=45093` (Bhattacharjee et al., 2001) | 203 | 12,600 | 5 | Parquet download, label encode, `0` missing, `StandardScaler` |
| `synth_sparse_highdim` | `data/synthetic.py` (`seed=42`) | 180 | 500 | 4 | Permuted columns, `StandardScaler`, informative indices logged |
| `synth_batch_shift` | `data/synthetic.py` (`seed=43`) | 240 | 300 | 3 | Two simulated batches (`batch_labels` logged), `StandardScaler` |
| `synth_hetero_reliability` | `data/synthetic.py` (`seed=44`) | 210 | 200 | 3 | Heterogeneous dispersion + 8 planted boundary points, `StandardScaler` |

## Reproduction

```powershell
python data/download_and_prepare.py
```

Raw Parquet downloads are cached in `data/raw/`, standardized `.npz` arrays are saved in `data/processed/`, and metadata is exported to `data/dataset_summary.json`. All scripts load data cleanly via `data.loader.load_dataset(name, standardize=True)`.
