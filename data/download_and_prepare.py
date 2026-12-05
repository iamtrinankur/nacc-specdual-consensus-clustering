"""Download, parse, preprocess, and verify all 8 benchmark datasets for NACC."""

from __future__ import annotations

import json
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import certifi
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.synthetic import SYNTHETIC_GENERATORS  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"

OPENML_DATASETS = {
    "leukemia": {
        "did": 1104,
        "parquet_url": "https://openml.org/datasets/0000/1104/dataset_1104.pq",
        "target_col": "CLASS",
        "source": "OpenML (did=1104) / Golub et al. (1999)",
        "license": "Public",
    },
    "colon": {
        "did": 45087,
        "parquet_url": "https://openml.org/datasets/0004/45087/dataset_45087.pq",
        "target_col": "class",
        "source": "OpenML (did=45087) / Alon et al. (1999)",
        "license": "Public",
    },
    "srbct": {
        "did": 45101,
        "parquet_url": "https://openml.org/datasets/0004/45101/dataset_45101.pq",
        "target_col": "CLASS",
        "source": "OpenML (did=45101) / Khan et al. (2001)",
        "license": "Public",
    },
    "lung": {
        "did": 45093,
        "parquet_url": "https://openml.org/datasets/0004/45093/dataset_45093.pq",
        "target_col": "type",
        "source": "OpenML (did=45093) / Bhattacharjee et al. (2001)",
        "license": "Public",
    },
}


def load_openml_dataset(name: str, info: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pq_path = RAW_DIR / f"{name}.pq"
    if not pq_path.exists() or pq_path.stat().st_size == 0:
        ctx = ssl.create_default_context(cafile=certifi.where())
        req = urllib.request.Request(info["parquet_url"], headers={"User-Agent": "NACC-Research/1.0"})
        with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
            pq_path.write_bytes(resp.read())

    df = pd.read_parquet(pq_path)
    target_col = info["target_col"]
    if target_col not in df.columns:
        target_col = df.columns[-1]
    feat_cols = [c for c in df.columns if c != target_col]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y_raw = df[target_col].astype(str).str.strip().to_numpy()
    le = LabelEncoder()
    y = le.fit_transform(y_raw).astype(int)
    return X, y, feat_cols


def clean_and_save(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str] | None = None,
    extra_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    n_missing = int(np.isnan(X).sum())
    if n_missing > 0:
        imputer = SimpleImputer(strategy="median")
        X = imputer.fit_transform(X)

    stds = np.std(X, axis=0)
    keep_mask = stds > 1e-12
    n_const_removed = int((~keep_mask).sum())
    X = X[:, keep_mask]

    if feature_names is not None:
        kept_names = [fn for fn, k in zip(feature_names, keep_mask) if k]
    else:
        kept_names = [f"f_{i}" for i in range(X.shape[1])]

    out_path = PROC_DIR / f"{name}.npz"
    np.savez_compressed(
        out_path,
        X=X.astype(np.float64),
        y=y.astype(int),
        feature_names=np.array(kept_names, dtype=object),
    )

    classes, counts = np.unique(y, return_counts=True)
    summary = {
        "name": name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(classes)),
        "class_counts": {str(int(c)): int(cnt) for c, cnt in zip(classes, counts)},
        "missing_imputed": n_missing,
        "constant_features_removed": n_const_removed,
        "p_over_n": round(float(X.shape[1]) / float(X.shape[0]), 3),
        "npz_path": str(out_path.relative_to(ROOT_DIR)).replace("\\", "/"),
    }
    if extra_meta:
        summary.update(extra_meta)
    return summary


def prepare_all() -> Dict[str, Any]:
    summaries: Dict[str, Any] = {}

    # 1. WDBC via scikit-learn
    wdbc = load_breast_cancer()
    summaries["wdbc"] = clean_and_save(
        "wdbc",
        wdbc.data.astype(np.float64),
        wdbc.target.astype(int),
        list(wdbc.feature_names),
        {"source": "scikit-learn load_breast_cancer (UCI WDBC)", "license": "BSD-3-Clause / CC BY 4.0"},
    )

    # 2-5. OpenML biomedical microarray datasets
    for name, info in OPENML_DATASETS.items():
        X, y, feat_cols = load_openml_dataset(name, info)
        summaries[name] = clean_and_save(
            name,
            X,
            y,
            feat_cols,
            {"source": info["source"], "license": info["license"], "openml_did": info["did"]},
        )

    # 6-8. Synthetic controllable datasets
    for name, gen_fn in SYNTHETIC_GENERATORS.items():
        X, y, meta = gen_fn()
        summaries[name] = clean_and_save(
            name,
            X,
            y,
            None,
            {"source": f"Generated via data/synthetic.py ({name})", "license": "MIT (Project-generated)", "synthetic_meta": meta},
        )

    summary_path = DATA_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries


if __name__ == "__main__":
    res = prepare_all()
    for k, v in res.items():
        print(f"{k:24s} | n={v['n_samples']:4d} | p={v['n_features']:5d} | K={v['n_classes']} | p/n={v['p_over_n']:7.2f} | counts={v['class_counts']}")
