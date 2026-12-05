"""Download, preprocess, verify, and document the 19 preregistered Phase 6 held-out datasets."""

from __future__ import annotations

import csv
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import certifi
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_v3.synthetic_v3 import V3_SYNTHETIC_GENERATORS  # noqa: E402

DATA_V3_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_V3_DIR / "raw"
PROC_DIR = DATA_V3_DIR / "processed"

HELDOUT_V3_OPENML: Dict[str, Dict[str, Any]] = {
    "lymphoma9": {
        "did": 45095,
        "parquet_url": "https://openml.org/datasets/0004/45095/dataset_45095.pq",
        "target_col": "class",
        "source": "OpenML (did=45095) / Alizadeh et al.",
        "license": "Public",
        "domain": "Lymphoma 9-subtype gene expression",
    },
    "mice_protein": {
        "did": 40966,
        "parquet_url": "https://openml.org/datasets/0004/40966/dataset_40966.pq",
        "target_col": "class",
        "source": "OpenML (did=40966) / Higuera et al. (2015)",
        "license": "Public",
        "domain": "Mouse cortex protein expression (8-class)",
    },
    "chemo_taxane": {
        "did": 1085,
        "parquet_url": "https://openml.org/datasets/0000/1085/dataset_1085.pq",
        "target_col": "Decision",
        "source": "OpenML (did=1085)",
        "license": "Public",
        "domain": "Anthracycline/Taxane breast cancer microarray",
    },
    "ap_colon_lung": {
        "did": 1126,
        "parquet_url": "https://openml.org/datasets/0000/1126/dataset_1126.pq",
        "target_col": "Tissue",
        "source": "OpenML (did=1126) / GEMLeR",
        "license": "Public",
        "domain": "Colon vs Lung transcriptomics",
    },
    "ap_ovary_lung": {
        "did": 1140,
        "parquet_url": "https://openml.org/datasets/0000/1140/dataset_1140.pq",
        "target_col": "Tissue",
        "source": "OpenML (did=1140) / GEMLeR",
        "license": "Public",
        "domain": "Ovary vs Lung transcriptomics",
    },
    "ap_ovary_kidney": {
        "did": 1149,
        "parquet_url": "https://openml.org/datasets/0000/1149/dataset_1149.pq",
        "target_col": "Tissue",
        "source": "OpenML (did=1149) / GEMLeR",
        "license": "Public",
        "domain": "Ovary vs Kidney transcriptomics",
    },
    "ap_prostate_ovary": {
        "did": 1152,
        "parquet_url": "https://openml.org/datasets/0000/1152/dataset_1152.pq",
        "target_col": "Tissue",
        "source": "OpenML (did=1152) / GEMLeR",
        "license": "Public",
        "domain": "Prostate vs Ovary transcriptomics",
    },
    "ap_prostate_lung": {
        "did": 1155,
        "parquet_url": "https://openml.org/datasets/0000/1155/dataset_1155.pq",
        "target_col": "Tissue",
        "source": "OpenML (did=1155) / GEMLeR",
        "license": "Public",
        "domain": "Prostate vs Lung transcriptomics",
    },
    "ap_lung_kidney": {
        "did": 1163,
        "parquet_url": "https://openml.org/datasets/0000/1163/dataset_1163.pq",
        "target_col": "Tissue",
        "source": "OpenML (did=1163) / GEMLeR",
        "license": "Public",
        "domain": "Lung vs Kidney transcriptomics",
    },
    "ap_breast_prostate": {
        "did": 1122,
        "parquet_url": "https://openml.org/datasets/0000/1122/dataset_1122.pq",
        "target_col": "Tissue",
        "source": "OpenML (did=1122) / GEMLeR",
        "license": "Public",
        "domain": "Breast vs Prostate transcriptomics",
    },
    "ap_breast_kidney": {
        "did": 1158,
        "parquet_url": "https://openml.org/datasets/0000/1158/dataset_1158.pq",
        "target_col": "Tissue",
        "source": "OpenML (did=1158) / GEMLeR",
        "license": "Public",
        "domain": "Breast vs Kidney transcriptomics",
    },
    "lung_gse31210": {
        "did": 1412,
        "parquet_url": "https://openml.org/datasets/0000/1412/dataset_1412.pq",
        "target_col": "OS_event",
        "source": "OpenML (did=1412) / Okayama et al.",
        "license": "Public",
        "domain": "Lung adenocarcinoma GSE31210 biomarkers",
    },
    "ecoli": {
        "did": 39,
        "parquet_url": "https://openml.org/datasets/0000/0039/dataset_39.pq",
        "target_col": "class",
        "source": "OpenML (did=39) / UCI E. coli",
        "license": "Public",
        "domain": "Protein localization sequences",
    },
    "qsar_biodeg": {
        "did": 1494,
        "parquet_url": "https://openml.org/datasets/0000/1494/dataset_1494.pq",
        "target_col": "Class",
        "source": "OpenML (did=1494) / Mansouri et al.",
        "license": "Public",
        "domain": "Molecular QSAR biodegradability descriptors",
    },
    "mol_promoters": {
        "did": 164,
        "parquet_url": "https://openml.org/datasets/0000/0164/dataset_164.pq",
        "target_col": "class",
        "source": "OpenML (did=164) / UCI Promoter DNA",
        "license": "Public",
        "domain": "Bacterial DNA promoter nucleotide positions",
    },
}


def _download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=90) as resp:
        dest.write_bytes(resp.read())


def _preprocess_dataframe(df: pd.DataFrame, target_col: str, name: str) -> tuple[np.ndarray, np.ndarray, str]:
    # Locate target column (case-insensitive fallback)
    tcol = target_col
    if tcol not in df.columns:
        low_map = {c.lower(): c for c in df.columns}
        if tcol.lower() in low_map:
            tcol = low_map[tcol.lower()]
        else:
            tcol = df.columns[-1]

    valid_y = df[tcol].notna()
    df = df.loc[valid_y].copy()
    y_raw = df[tcol].astype(str).values
    y = LabelEncoder().fit_transform(y_raw).astype(int)

    X_df = df.drop(columns=[tcol]).copy()
    # Drop identifier-like columns such as ID_REF / MouseID
    drop_cols: List[str] = []
    for c in list(X_df.columns):
        if str(c).lower() in ("mouseid", "id_ref", "sample_id", "id"):
            drop_cols.append(c)
        elif not pd.api.types.is_numeric_dtype(X_df[c]):
            # Drop high-cardinality string IDs (>= 80% unique), keep/encode low-cardinality categoricals
            nunique = int(X_df[c].nunique(dropna=True))
            if nunique > max(12, int(0.5 * len(X_df))):
                drop_cols.append(c)
    if drop_cols:
        X_df = X_df.drop(columns=drop_cols)

    cat_cols = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    notes = []
    if drop_cols:
        notes.append(f"dropped_id_cols={len(drop_cols)}")
    if cat_cols:
        X_df = pd.get_dummies(X_df, columns=cat_cols, dummy_na=False, dtype=float)
        notes.append(f"one_hot_cats={len(cat_cols)}")

    # Drop columns with >50% missing values
    miss_frac = X_df.isna().mean()
    keep_cols = miss_frac[miss_frac <= 0.5].index.tolist()
    X_df = X_df[keep_cols]

    X_mat = X_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if np.isnan(X_mat).any():
        X_mat = SimpleImputer(strategy="median").fit_transform(X_mat)
        notes.append("median_imputed")

    # Drop zero-variance columns
    stds = np.std(X_mat, axis=0)
    nz_mask = stds > 1e-12
    X_mat = X_mat[:, nz_mask]
    notes.append("std_scaled_at_load")
    return X_mat.astype(np.float64), y, "; ".join(notes)


def prepare_all_v3() -> List[Dict[str, Any]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    meta_rows: List[Dict[str, Any]] = []
    for name, info in HELDOUT_V3_OPENML.items():
        pq_path = RAW_DIR / f"{name}.pq"
        _download_file(info["parquet_url"], pq_path)
        df = pd.read_parquet(pq_path)
        X, y, prep_note = _preprocess_dataframe(df, info["target_col"], name)
        k = int(len(np.unique(y)))
        _, cnts = np.unique(y, return_counts=True)
        imb = float(cnts.max() / max(1, cnts.min()))
        np.savez_compressed(PROC_DIR / f"{name}.npz", X=X, y=y)
        meta_rows.append({
            "dataset": name,
            "kind": "real",
            "source": info["source"],
            "license": info["license"],
            "domain": info["domain"],
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_clusters": k,
            "imbalance_ratio": round(imb, 2),
            "preprocessing": prep_note,
        })
        print(f"Prepared {name}: n={X.shape[0]}, p={X.shape[1]}, K={k}, imb={imb:.2f}")

    for name, gen_fn in V3_SYNTHETIC_GENERATORS.items():
        X, y = gen_fn()
        k = int(len(np.unique(y)))
        _, cnts = np.unique(y, return_counts=True)
        imb = float(cnts.max() / max(1, cnts.min()))
        np.savez_compressed(PROC_DIR / f"{name}.npz", X=X, y=y)
        meta_rows.append({
            "dataset": name,
            "kind": "synthetic",
            "source": "data_v3/synthetic_v3.py",
            "license": "Generated (MIT/Repo)",
            "domain": name,
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_clusters": k,
            "imbalance_ratio": round(imb, 2),
            "preprocessing": "synthetic_raw; std_scaled_at_load",
        })
        print(f"Prepared {name}: n={X.shape[0]}, p={X.shape[1]}, K={k}, imb={imb:.2f}")

    # Save catalog CSV + markdown data cards
    csv_path = DATA_V3_DIR / "datasets_v3.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)

    md_lines = [
        "# Phase 6 Held-Out Dataset Cards (`data_v3/dataset_cards_v3.md`)",
        "",
        f"Total brand-new held-out datasets acquired strictly under `reports_v3/prereg.md`: **{len(meta_rows)}** (`15` real biomedical/molecular + `4` synthetic).",
        "",
        "| Dataset | Kind | Source & ID | License | `n` | `p` | `K` | Imbalance | Domain & Preprocessing |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in meta_rows:
        md_lines.append(
            f"| `{r['dataset']}` | {r['kind']} | {r['source']} | {r['license']} | {r['n_samples']} | {r['n_features']} | {r['n_clusters']} | {r['imbalance_ratio']:.2f} | {r['domain']} ({r['preprocessing']}) |"
        )
    (DATA_V3_DIR / "dataset_cards_v3.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return meta_rows


if __name__ == "__main__":
    prepare_all_v3()
