"""Dataset loader for the 19 brand-new Phase 6 held-out datasets (`data_v3/`)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

V3_DATA_DIR = Path(__file__).resolve().parent
V3_PROC_DIR = V3_DATA_DIR / "processed"

HELDOUT_V3_DATASETS: List[str] = [
    "lymphoma9",
    "mice_protein",
    "chemo_taxane",
    "ap_colon_lung",
    "ap_ovary_lung",
    "ap_ovary_kidney",
    "ap_prostate_ovary",
    "ap_prostate_lung",
    "ap_lung_kidney",
    "ap_breast_prostate",
    "ap_breast_kidney",
    "lung_gse31210",
    "ecoli",
    "qsar_biodeg",
    "mol_promoters",
    "synth_v3_sparse",
    "synth_v3_heavytail",
    "synth_v3_imbalanced",
    "synth_v3_nonlinear",
]


def load_dataset_v3(
    name: str,
    standardize: bool = True,
    max_features: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load any Phase 6 held-out dataset from ``data_v3/processed/``."""
    npz_path = V3_PROC_DIR / f"{name}.npz"
    if not npz_path.exists():
        from data_v3.download_and_prepare_v3 import prepare_all_v3

        prepare_all_v3()
        if not npz_path.exists():
            raise FileNotFoundError(f"Unknown v3 dataset: {name}")

    bundle = np.load(npz_path, allow_pickle=True)
    X = bundle["X"].astype(np.float64)
    y = bundle["y"].astype(int)

    if max_features is not None and X.shape[1] > max_features:
        variances = np.var(X, axis=0)
        top_idx = np.argsort(variances)[::-1][:max_features]
        top_idx.sort()
        X = X[:, top_idx]

    if standardize:
        X = StandardScaler().fit_transform(X)

    return X, y
