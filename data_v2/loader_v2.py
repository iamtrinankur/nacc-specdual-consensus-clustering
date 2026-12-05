"""Unified dataset loader covering both development (data/) and held-out/external (data_v2/) cohorts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DEV_PROC_DIR = ROOT_DIR / "data" / "processed"
V2_PROC_DIR = Path(__file__).resolve().parent / "processed"

DEV_DATASETS: List[str] = [
    "wdbc",
    "leukemia",
    "colon",
    "srbct",
    "lung",
    "synth_sparse_highdim",
    "synth_batch_shift",
    "synth_hetero_reliability",
]

HELDOUT_DATASETS: List[str] = [
    "breast_vantveer",
    "cns",
    "dlbcl",
    "gli",
    "lymphoma3",
    "mll",
    "ovarian",
    "prostate",
    "smk",
    "arcene",
    "dermatology",
    "parkinsons",
    "synth_highdim_tnoise",
    "synth_imbalanced_omics",
    "synth_nonlinear_manifold",
]

HELDOUT_ROBUSTNESS_SUBSET: List[str] = [
    "cns",
    "mll",
    "ovarian",
    "prostate",
    "dermatology",
    "synth_highdim_tnoise",
]


def load_dataset_v2(
    name: str,
    standardize: bool = True,
    max_features: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load any dataset from ``data_v2/processed/`` or fallback to ``data/processed/``."""
    v2_path = V2_PROC_DIR / f"{name}.npz"
    dev_path = DEV_PROC_DIR / f"{name}.npz"
    npz_path = v2_path if v2_path.exists() else dev_path
    if not npz_path.exists():
        if name in HELDOUT_DATASETS or name == "bladderbatch":
            from data_v2.download_and_prepare_v2 import prepare_all_v2
            prepare_all_v2()
            npz_path = V2_PROC_DIR / f"{name}.npz"
        else:
            from data.download_and_prepare import prepare_all
            prepare_all()
            npz_path = DEV_PROC_DIR / f"{name}.npz"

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


def load_bladderbatch(standardize: bool = True, max_features: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Load real multi-batch bladder cohort with cancer, outcome, and batch labels."""
    npz_path = V2_PROC_DIR / "bladderbatch.npz"
    if not npz_path.exists():
        from data_v2.download_and_prepare_v2 import prepare_bladderbatch
        prepare_bladderbatch()

    bundle = np.load(npz_path, allow_pickle=True)
    X = bundle["X"].astype(np.float64)
    if max_features is not None and X.shape[1] > max_features:
        variances = np.var(X, axis=0)
        top_idx = np.argsort(variances)[::-1][:max_features]
        top_idx.sort()
        X = X[:, top_idx]
    if standardize:
        X = StandardScaler().fit_transform(X)
    return {
        "X": X,
        "y_cancer": bundle["y"].astype(int),
        "y_outcome": bundle["y_outcome"].astype(int),
        "batch_labels": bundle["batch_labels"].astype(int),
    }
