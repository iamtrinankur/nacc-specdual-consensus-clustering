"""Part A: Re-run the 23 frozen original methods across 15 held-out datasets x 10 seeds in batches."""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v2.loader_v2 import HELDOUT_DATASETS, load_dataset_v2  # noqa: E402
from experiments.registry import build_all_methods  # noqa: E402
from src.nacc.validation import evaluate_downstream_classifiers  # noqa: E402
from src.utils import compute_external_metrics, compute_internal_metrics  # noqa: E402


def _run_one_dataset_seed(
    ds_name: str, cfg: Dict[str, Any], seed_idx: int, seed: int, n_seeds: int
) -> List[Dict[str, Any]]:
    X, y = load_dataset_v2(ds_name, standardize=True)
    n, p = X.shape
    k = int(len(np.unique(y)))
    t_ds = time.perf_counter()

    rows: List[Dict[str, Any]] = []
    methods = build_all_methods(cfg)
    run_ds_cv = seed_idx < 3
    track_mem = seed_idx == 0

    for family, model in methods:
        if track_mem:
            tracemalloc.start()
        t0 = time.perf_counter()
        model.fit(X, n_clusters=k, seed=seed)
        elapsed = float(time.perf_counter() - t0)
        if track_mem:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = float(peak_bytes) / (1024.0 * 1024.0)
        else:
            peak_mb = np.nan

        labels = model.predict_labels()
        rel = model.get_reliability()
        internal = compute_internal_metrics(X, labels)
        external = compute_external_metrics(y, labels)

        stab = rel.get("stability_scores")
        mean_stab = float(np.mean(stab)) if stab is not None else np.nan
        g_prop = rel.get("group_proportions", {})
        fw = rel.get("feature_weights")
        mean_fw = float(np.mean(fw)) if fw is not None else 1.0

        row: Dict[str, Any] = {
            "dataset": ds_name,
            "split": "heldout",
            "k_mode": "oracle",
            "n_samples": n,
            "n_features": p,
            "n_classes": k,
            "seed": seed,
            "family": family,
            "method": model.name,
            "runtime_sec": elapsed,
            "peak_mem_mb": peak_mb,
            "ari": external["ari"],
            "nmi": external["nmi"],
            "ami": external["ami"],
            "purity": external["purity"],
            "silhouette": internal["silhouette"],
            "davies_bouldin": internal["davies_bouldin"],
            "calinski_harabasz": internal["calinski_harabasz"],
            "dunn": internal["dunn"],
            "mean_stability": mean_stab,
            "core_frac": g_prop.get("Core", np.nan),
            "halo_frac": g_prop.get("Halo", np.nan),
            "uncertain_frac": g_prop.get("Uncertain", np.nan),
            "consensus_sharpness": rel.get("consensus_sharpness", np.nan),
            "mean_feature_weight": mean_fw,
        }

        if run_ds_cv:
            ds_res = evaluate_downstream_classifiers(
                X, y, labels, feature_weights=fw, n_splits=5, seed=seed
            )
            for probe_key, vals in ds_res.items():
                row[f"{probe_key}_acc"] = vals["accuracy"]
                row[f"{probe_key}_f1"] = vals["macro_f1"]

        rows.append(row)
    print(f"[HeldOut-Bench] {ds_name} seed {seed_idx + 1}/{n_seeds} ({time.perf_counter() - t_ds:.1f}s)", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "benchmark.yaml"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    datasets: List[str] = args.datasets if args.datasets else list(HELDOUT_DATASETS)
    seeds: List[int] = [int(s) for s in cfg["seeds"]]

    raw_dir = ROOT / "results_v2" / "raw"
    batch_dir = raw_dir / "part_a_batches"
    agg_dir = ROOT / "results_v2" / "aggregated"
    raw_dir.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "config": cfg,
        "heldout_datasets": HELDOUT_DATASETS,
        "k_mode": "oracle",
    }
    (raw_dir / "run_metadata_v2.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Sort datasets by (n * p) descending for longest-job-first scheduling
    sizes = {}
    for ds in datasets:
        X, _ = load_dataset_v2(ds, standardize=False)
        sizes[ds] = X.shape[0] * X.shape[1]
    ordered_datasets = sorted(datasets, key=lambda d: sizes[d], reverse=True)

    t_start = time.perf_counter()
    # Run in batches of 3 datasets so results are persisted frequently
    pending = [ds for ds in ordered_datasets if args.force or not (batch_dir / f"{ds}.csv").exists()]
    batch_size = 3
    for b_idx in range(0, len(pending), batch_size):
        batch_ds = pending[b_idx : b_idx + batch_size]
        print(f"[HeldOut-Bench] Starting batch {b_idx // batch_size + 1}: {batch_ds}", flush=True)
        jobs = [(ds, idx, seed) for ds in batch_ds for idx, seed in enumerate(seeds)]
        ds_rows: Dict[str, List[Dict[str, Any]]] = {ds: [] for ds in batch_ds}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(_run_one_dataset_seed, ds, cfg, idx, seed, len(seeds)): ds
                for ds, idx, seed in jobs
            }
            for fut in as_completed(futs):
                ds = futs[fut]
                ds_rows[ds].extend(fut.result())
        for ds in batch_ds:
            b_df = pd.DataFrame(ds_rows[ds]).sort_values(["seed", "family", "method"]).reset_index(drop=True)
            b_df.to_csv(batch_dir / f"{ds}.csv", index=False)
            print(f"[HeldOut-Bench] Saved batch checkpoint {ds} ({len(b_df)} rows)", flush=True)

    # Merge all 15 held-out dataset CSVs
    frames = [pd.read_csv(batch_dir / f"{ds}.csv") for ds in HELDOUT_DATASETS if (batch_dir / f"{ds}.csv").exists()]
    df = pd.concat(frames, ignore_index=True)
    df["dataset"] = pd.Categorical(df["dataset"], categories=HELDOUT_DATASETS, ordered=True)
    df = df.sort_values(["dataset", "seed", "family", "method"]).reset_index(drop=True)
    raw_csv = raw_dir / "heldout_benchmark_runs.csv"
    df.to_csv(raw_csv, index=False)

    metric_cols = [
        "ari", "nmi", "ami", "purity", "silhouette", "davies_bouldin", "dunn",
        "mean_stability", "core_frac", "halo_frac", "uncertain_frac",
        "consensus_sharpness", "runtime_sec", "peak_mem_mb",
        "weighted_features_knn_acc", "weighted_features_rf_acc", "weighted_features_svm_acc",
        "cluster_augmented_knn_acc", "cluster_augmented_rf_acc", "cluster_augmented_svm_acc",
        "cluster_augmented_rf_f1", "cluster_augmented_svm_f1",
    ]
    metric_cols = [c for c in metric_cols if c in df.columns]

    agg_records = []
    for (ds_name, family, method), grp in df.groupby(["dataset", "family", "method"], observed=True, sort=False):
        rec: Dict[str, Any] = {"dataset": str(ds_name), "split": "heldout", "family": family, "method": method, "n_seeds": len(grp)}
        for col in metric_cols:
            vals = grp[col].dropna()
            if len(vals) > 0:
                mean_v = float(vals.mean())
                std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                ci95 = 1.96 * std_v / np.sqrt(len(vals))
                rec[f"{col}_mean"] = mean_v
                rec[f"{col}_std"] = std_v
                rec[f"{col}_ci95"] = float(ci95)
            else:
                rec[f"{col}_mean"] = np.nan
                rec[f"{col}_std"] = np.nan
                rec[f"{col}_ci95"] = np.nan
        agg_records.append(rec)

    agg_df = pd.DataFrame(agg_records)
    agg_df.to_csv(agg_dir / "heldout_benchmark_summary.csv", index=False)
    print(f"[HeldOut-Bench] Completed {len(df)} runs in {time.perf_counter() - t_start:.1f}s -> {raw_csv}", flush=True)


if __name__ == "__main__":
    main()
