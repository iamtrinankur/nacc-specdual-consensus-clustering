"""Download, parse, preprocess, and document all 15 held-out datasets + real bladderbatch cohort."""

from __future__ import annotations

import csv
import json
import ssl
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import certifi
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_v2.synthetic_v2 import HELDOUT_SYNTHETIC_GENERATORS  # noqa: E402

DATA_V2_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_V2_DIR / "raw"
PROC_DIR = DATA_V2_DIR / "processed"

HELDOUT_OPENML_DATASETS: Dict[str, Dict[str, Any]] = {
    "breast_vantveer": {
        "did": 45085,
        "parquet_url": "https://openml.org/datasets/0004/45085/dataset_45085.pq",
        "target_col": "Class",
        "source": "OpenML (did=45085) / van 't Veer et al. (2002)",
        "license": "Public",
        "domain": "Breast cancer microarray (24,481 genes)",
    },
    "cns": {
        "did": 45086,
        "parquet_url": "https://openml.org/datasets/0004/45086/dataset_45086.pq",
        "target_col": "CLASS",
        "source": "OpenML (did=45086) / Pomeroy et al. (2002)",
        "license": "Public",
        "domain": "CNS embryonal tumor microarray",
    },
    "dlbcl": {
        "did": 45088,
        "parquet_url": "https://openml.org/datasets/0004/45088/dataset_45088.pq",
        "target_col": "class",
        "source": "OpenML (did=45088) / Shipp et al. (2002)",
        "license": "Public",
        "domain": "Diffuse large B-cell lymphoma microarray",
    },
    "gli": {
        "did": 45089,
        "parquet_url": "https://openml.org/datasets/0004/45089/dataset_45089.pq",
        "target_col": "class",
        "source": "OpenML (did=45089) / Nutt et al. (2003)",
        "license": "Public",
        "domain": "Glioma gene expression microarray",
    },
    "lymphoma3": {
        "did": 45094,
        "parquet_url": "https://openml.org/datasets/0004/45094/dataset_45094.pq",
        "target_col": "class",
        "source": "OpenML (did=45094) / Alizadeh et al. (2000)",
        "license": "Public",
        "domain": "Lymphoma 3-subtype gene expression",
    },
    "mll": {
        "did": 45097,
        "parquet_url": "https://openml.org/datasets/0004/45097/dataset_45097.pq",
        "target_col": "class",
        "source": "OpenML (did=45097) / Armstrong et al. (2002)",
        "license": "Public",
        "domain": "Mixed-lineage leukemia 3-class microarray",
    },
    "ovarian": {
        "did": 45098,
        "parquet_url": "https://openml.org/datasets/0004/45098/dataset_45098.pq",
        "target_col": "Class",
        "source": "OpenML (did=45098) / Petricoin et al. (2002)",
        "license": "Public",
        "domain": "Ovarian SELDI-TOF proteomic spectra",
    },
    "prostate": {
        "did": 45099,
        "parquet_url": "https://openml.org/datasets/0004/45099/dataset_45099.pq",
        "target_col": "class",
        "source": "OpenML (did=45099) / Singh et al. (2002)",
        "license": "Public",
        "domain": "Prostate cancer gene expression microarray",
    },
    "smk": {
        "did": 45100,
        "parquet_url": "https://openml.org/datasets/0004/45100/dataset_45100.pq",
        "target_col": "att1",
        "source": "OpenML (did=45100) / Spira et al. (2007)",
        "license": "Public",
        "domain": "Smoker bronchial airway gene expression",
    },
    "arcene": {
        "did": 1458,
        "parquet_url": "https://openml.org/datasets/0000/1458/dataset_1458.pq",
        "target_col": "Class",
        "source": "OpenML (did=1458) / Guyon et al. NIPS 2003",
        "license": "Public",
        "domain": "Cancer mass-spectrometry proteomics (with distractor probes)",
    },
    "dermatology": {
        "did": 35,
        "parquet_url": "https://openml.org/datasets/0000/0035/dataset_35.pq",
        "target_col": "class",
        "source": "OpenML (did=35) / UCI Dermatology (Guvenir et al. 1998)",
        "license": "Public",
        "domain": "Clinical dermatology 6-class diagnosis",
    },
    "parkinsons": {
        "did": 1488,
        "parquet_url": "https://openml.org/datasets/0000/1488/dataset_1488.pq",
        "target_col": "Class",
        "source": "OpenML (did=1488) / UCI Parkinsons (Little et al. 2007)",
        "license": "Public",
        "domain": "Biomedical voice dysphonia measurements",
    },
}


def _fetch_bytes(url: str, dest: Path) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(url, headers={"User-Agent": "NACC-Research/2.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
        dest.write_bytes(resp.read())


def _resolve_openml_parquet_url(did: int, fallback_url: str) -> str:
    ctx = ssl.create_default_context(cafile=certifi.where())
    meta_url = f"https://www.openml.org/api/v1/json/data/{did}"
    try:
        req = urllib.request.Request(meta_url, headers={"User-Agent": "NACC-Research/2.0"})
        with urllib.request.urlopen(req, context=ctx, timeout=20) as resp:
            desc = json.loads(resp.read().decode())["data_set_description"]
        if desc.get("parquet_url"):
            return str(desc["parquet_url"])
    except Exception:
        pass
    return fallback_url


def load_openml_heldout(name: str, info: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    pq_path = RAW_DIR / f"{name}.pq"
    if not pq_path.exists() or pq_path.stat().st_size == 0:
        url = _resolve_openml_parquet_url(int(info["did"]), info["parquet_url"])
        _fetch_bytes(url, pq_path)

    df = pd.read_parquet(pq_path)
    target_col = info["target_col"]
    if target_col not in df.columns:
        target_col = df.columns[-1]
    feat_cols = [c for c in df.columns if c != target_col]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y_raw = df[target_col].astype(str).str.strip().to_numpy()
    y = LabelEncoder().fit_transform(y_raw).astype(int)
    return X, y, feat_cols


def clean_and_save_v2(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str] | None = None,
    extra_meta: Dict[str, Any] | None = None,
    extra_arrays: Dict[str, np.ndarray] | None = None,
) -> Dict[str, Any]:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    n_missing = int(np.isnan(X).sum())
    if n_missing > 0:
        # Drop columns that are 100% NaN before median imputation
        all_nan = np.all(np.isnan(X), axis=0)
        if np.any(all_nan):
            X = X[:, ~all_nan]
            if feature_names is not None:
                feature_names = [fn for fn, drop in zip(feature_names, all_nan) if not drop]
        X = SimpleImputer(strategy="median").fit_transform(X)

    stds = np.std(X, axis=0)
    keep_mask = stds > 1e-12
    n_const_removed = int((~keep_mask).sum())
    X = X[:, keep_mask]

    if feature_names is not None:
        kept_names = [fn for fn, k in zip(feature_names, keep_mask) if k]
    else:
        kept_names = [f"f_{i}" for i in range(X.shape[1])]

    out_path = PROC_DIR / f"{name}.npz"
    save_kwargs: Dict[str, Any] = {
        "X": X.astype(np.float64),
        "y": y.astype(int),
        "feature_names": np.array(kept_names, dtype=object),
    }
    if extra_arrays:
        save_kwargs.update(extra_arrays)
    np.savez_compressed(out_path, **save_kwargs)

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


def prepare_bladderbatch() -> Dict[str, Any]:
    """Download and preprocess real Leek et al. (2010) bladderbatch cohort (57 x 22,283, 5 batches)."""
    expr_path = RAW_DIR / "bladder-expr.txt"
    pheno_path = RAW_DIR / "bladder-pheno.txt"
    _fetch_bytes("https://raw.githubusercontent.com/brentp/combat.py/master/bladder-expr.txt", expr_path)
    _fetch_bytes("https://raw.githubusercontent.com/brentp/combat.py/master/bladder-pheno.txt", pheno_path)

    pheno = pd.read_csv(pheno_path, sep="\t")
    expr = pd.read_csv(expr_path, sep="\t", index_col=0)
    # Align sample columns (CEL filenames) with pheno['cel']
    sample_cols = [c for c in pheno["cel"].tolist() if c in expr.columns]
    pheno = pheno.set_index("cel").loc[sample_cols].reset_index()
    X = expr[sample_cols].T.to_numpy(dtype=np.float64)
    feat_names = [str(idx) for idx in expr.index]

    y_cancer = LabelEncoder().fit_transform(pheno["cancer"].astype(str).to_numpy()).astype(int)
    y_outcome = LabelEncoder().fit_transform(pheno["outcome"].astype(str).to_numpy()).astype(int)
    batch_labels = LabelEncoder().fit_transform(pheno["batch"].astype(str).to_numpy()).astype(int)

    return clean_and_save_v2(
        "bladderbatch",
        X,
        y_cancer,
        feature_names=feat_names,
        extra_meta={
            "source": "Leek et al. (2010) Bioconductor bladderbatch via brentp/combat.py mirror",
            "license": "Artistic-2.0 / Bioconductor public benchmark",
            "domain": "Real multi-batch bladder microarray (5 batches, 3 cancer classes, 5 outcome subtypes)",
            "n_batches": int(len(np.unique(batch_labels))),
            "role": "Real batch-confounded evaluation (Part B3 & Part C1)",
        },
        extra_arrays={"y_outcome": y_outcome, "batch_labels": batch_labels},
    )


def prepare_all_v2() -> Dict[str, Any]:
    summaries: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for name, info in HELDOUT_OPENML_DATASETS.items():
        X, y, feat_cols = load_openml_heldout(name, info)
        preproc = (
            f"Parquet ingestion (did={info['did']}); numeric coercion; median imputation; "
            f"zero-variance removal; StandardScaler at load time"
        )
        s = clean_and_save_v2(
            name,
            X,
            y,
            feat_cols,
            {
                "source": info["source"],
                "license": info["license"],
                "openml_did": info["did"],
                "domain": info["domain"],
                "role": "Held-out benchmark (Part A/B/C)",
            },
        )
        summaries[name] = s
        csv_rows.append({
            "name": name,
            "source": info["source"],
            "license": info["license"],
            "n_samples": s["n_samples"],
            "n_features": s["n_features"],
            "n_classes": s["n_classes"],
            "missing_imputed": s["missing_imputed"],
            "preprocessing": preproc,
            "domain": info["domain"],
        })

    for name, gen_fn in HELDOUT_SYNTHETIC_GENERATORS.items():
        X, y, meta = gen_fn()
        s = clean_and_save_v2(
            name,
            X,
            y,
            None,
            {
                "source": f"Generated via data_v2/synthetic_v2.py ({name})",
                "license": "MIT (Project-generated)",
                "domain": f"Controlled synthetic held-out ({name})",
                "synthetic_meta": meta,
                "role": "Held-out synthetic benchmark (Part A/B/C)",
            },
        )
        summaries[name] = s
        csv_rows.append({
            "name": name,
            "source": s["source"],
            "license": s["license"],
            "n_samples": s["n_samples"],
            "n_features": s["n_features"],
            "n_classes": s["n_classes"],
            "missing_imputed": s["missing_imputed"],
            "preprocessing": "Synthetic generator + zero-variance check + StandardScaler at load time",
            "domain": s["domain"],
        })

    # External real batch-confounded cohort (reserved for B3 / C1)
    bb_summary = prepare_bladderbatch()
    summaries["bladderbatch"] = bb_summary

    (DATA_V2_DIR / "dataset_summary_v2.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with open(DATA_V2_DIR / "datasets_v2.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["name", "source", "license", "n_samples", "n_features", "n_classes", "missing_imputed", "preprocessing", "domain"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write dataset cards markdown
    card_lines = [
        "# Held-Out & External Batch Dataset Cards (`data_v2/`)",
        "",
        "All held-out datasets were selected via preregistered metadata rules (`reports_v2/prereg.md`) prior to any clustering evaluation and preprocessed identically to `data/download_and_prepare.py` (median imputation, zero-variance column removal, `StandardScaler` at load time).",
        "",
        "## 1. Held-Out Part A/B/C Datasets (`n_held = 15`)",
        "",
        "| Name | Source | License | $n$ | $p$ | $K$ | $p/n$ | Missing Imputed | Domain / Notes |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in csv_rows:
        s = summaries[r["name"]]
        card_lines.append(
            f"| `{r['name']}` | {r['source']} | {r['license']} | {s['n_samples']} | {s['n_features']} | {s['n_classes']} | {s['p_over_n']} | {s['missing_imputed']} | {r['domain']} |"
        )
    card_lines.extend([
        "",
        "## 2. External Real Multi-Batch Dataset (Reserved for Part B3 & Part C1)",
        "",
        f"- **`bladderbatch`:** {bb_summary['source']} ({bb_summary['license']}); $n={bb_summary['n_samples']}$, $p={bb_summary['n_features']}$, $K={bb_summary['n_classes']}$ cancer classes (`Normal`, `Cancer`, `Biopsy`), $5$ technical batches (`batch` 1–5). Preprocessing: Affymetrix expression matrix aligned to sample metadata, zero-variance check ({bb_summary['constant_features_removed']} removed), `StandardScaler` at load time.",
    ])
    (DATA_V2_DIR / "dataset_cards_v2.md").write_text("\n".join(card_lines) + "\n", encoding="utf-8")
    return summaries


if __name__ == "__main__":
    res = prepare_all_v2()
    for k, v in res.items():
        print(f"{k:26s} | n={v['n_samples']:4d} | p={v['n_features']:5d} | K={v['n_classes']} | miss={v['missing_imputed']:5d} | counts={v['class_counts']}")
