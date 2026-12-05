"""Part B (Task B1): Dev-only calibration check of NACC_Auto on the 8 development datasets."""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import load_dataset  # noqa: E402
from data_v2.loader_v2 import DEV_DATASETS  # noqa: E402
from src.extensions_v2.auto_nacc import NACC_Auto, diagnose_data_regime  # noqa: E402
from src.nacc import NACC  # noqa: E402
from src.nacc.perturbations import apply_perturbation  # noqa: E402
from src.utils import compute_external_metrics  # noqa: E402


def main() -> None:
    rows = []
    # 1. Clean 8 dev datasets x 3 seeds
    for ds in DEV_DATASETS:
        X, y = load_dataset(ds, standardize=True)
        k = int(len(np.unique(y)))
        _, diag = diagnose_data_regime(X, n_clusters=k, seed=42)
        for s in [42, 43, 44]:
            m_ref = NACC(variant="V6", opt_mode="hybrid", n_partitions=24, pop_size=8, n_iters=6).fit(X, n_clusters=k, seed=s)
            m_auto = NACC_Auto(n_partitions=24, pop_size=8, n_iters=6).fit(X, n_clusters=k, seed=s)
            ari_ref = compute_external_metrics(y, m_ref.predict_labels())["ari"]
            ari_auto = compute_external_metrics(y, m_auto.predict_labels())["ari"]
            rows.append({
                "suite": "dev_clean",
                "dataset": ds,
                "seed": s,
                "regime": diag["regime"],
                "ari_v6": ari_ref,
                "ari_auto": ari_auto,
                "delta": ari_auto - ari_ref,
            })

    # 2. Dev outliers stress (including lower 0.17 ~ 5% outlier fraction and 0.25, 0.50)
    for ds in ["wdbc", "leukemia", "srbct", "synth_sparse_highdim", "synth_hetero_reliability"]:
        X, y = load_dataset(ds, standardize=True)
        k = int(len(np.unique(y)))
        for lvl in [0.17, 0.25, 0.50]:
            Xp, _, _ = apply_perturbation(X, "outliers", level=lvl, seed=42 + int(lvl * 100))
            _, diag = diagnose_data_regime(Xp, n_clusters=k, seed=42)
            m_ref = NACC(variant="V6", opt_mode="hybrid", n_partitions=20, pop_size=6, n_iters=4).fit(Xp, n_clusters=k, seed=42)
            m_auto = NACC_Auto(n_partitions=20, pop_size=6, n_iters=4).fit(Xp, n_clusters=k, seed=42)
            ari_ref = compute_external_metrics(y, m_ref.predict_labels())["ari"]
            ari_auto = compute_external_metrics(y, m_auto.predict_labels())["ari"]
            rows.append({
                "suite": f"dev_outliers_{lvl}",
                "dataset": ds,
                "seed": 42,
                "regime": diag["regime"],
                "ari_v6": ari_ref,
                "ari_auto": ari_auto,
                "delta": ari_auto - ari_ref,
            })

    df = pd.DataFrame(rows)
    out_dir = ROOT / "results_v2" / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "part_b_dev_calibration.csv", index=False)
    print(df.groupby(["suite", "dataset", "regime"], as_index=False)[["ari_v6", "ari_auto", "delta"]].mean().to_string(index=False))


if __name__ == "__main__":
    main()
