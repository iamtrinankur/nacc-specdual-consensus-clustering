"""Unified dataset loader with reproducible preprocessing for NACC experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent
PROC_DIR = DATA_DIR / "processed"


def load_dataset(
    name: str,
    standardize: bool = True,
    max_features: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a prepared dataset from ``data/processed/<name>.npz``.

    Parameters
    ----------
    name:
        Dataset key (e.g. ``'leukemia'``, ``'wdbc'``, ``'synth_sparse_highdim'``).
    standardize:
        Whether to apply zero-mean unit-variance standardization.
    max_features:
        Optional deterministic top-variance pre-screening cap when $p$ exceeds
        ``max_features`` (applied before standardization).
    """
    npz_path = PROC_DIR / f"{name}.npz"
    if not npz_path.exists():
        from data.download_and_prepare import prepare_all
        prepare_all()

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
