"""Part A: Run frozen perturbation protocol on the 6-dataset held-out robustness subset."""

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
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v2.loader_v2 import HELDOUT_ROBUSTNESS_SUBSET, load_dataset_v2  # noqa: E402
from experiments.registry import build_robustness_methods  # noqa: E402
from src.nacc import NACC  # noqa: E402
from src.nacc.perturbations import apply_perturbation  # noqa: E402
from src.utils import compute_external_metrics, compute_internal_metrics  # noqa: E402


def _run_rob_dataset(ds_name: str, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    rcfg = cfg["robustness"]
    seeds: List[int] = [int(s) for s in rcfg["seeds"]]
    pert_types: List[str] = rcfg["perturbation_types"]
    levels: List[float] = [float(l) for l in rcfg["levels"]]

    X, y = load_dataset_v2(ds_name, standardize=True)
    k = int(len(np.unique(y)))
    t_ds = time.perf_counter()
    print(f"[HeldOut-Rob] Start {ds_name} (n={X.shape[0]}, p={X.shape[1]}, K={k})", flush=True)

    rows: List[Dict[str, Any]] = []
    for p_idx, ptype in enumerate(pert_types):
        for lvl in levels:
            for seed in seeds:
                p_seed = seed + 1000 * p_idx + int(round(lvl * 100))
                X_pert, present_mask, _ = apply_perturbation(X, ptype, lvl, seed=p_seed)
                active_idx = np.where(present_mask)[0]
                X_use = X_pert[active_idx]
                y_use = y[active_idx]

                for family, model in build_robustness_methods(cfg):
                    model.fit(X_use, n_clusters=k, seed=seed)
                    labels = model.predict_labels()
                    rel = model.get_reliability()
                    ext = compute_external_metrics(y_use, labels)
                    inte = compute_internal_metrics(X_use, labels)
                    stab = rel.get("stability_scores")
                    g_prop = rel.get("group_proportions", {})
                    rows.append({
                        "dataset": ds_name,
                        "perturbation": ptype,
                        "level": lvl,
                        "seed": seed,
                        "family": family,
                        "method": model.name,
                        "ari": ext["ari"],
                        "nmi": ext["nmi"],
                        "silhouette": inte["silhouette"],
                        "mean_stability": float(np.mean(stab)) if stab is not None else np.nan,
                        "core_frac": g_prop.get("Core", np.nan),
                        "halo_frac": g_prop.get("Halo", np.nan),
                        "uncertain_frac": g_prop.get("Uncertain", np.nan),
                    })
        print(f"[HeldOut-Rob] {ds_name} {ptype} done ({time.perf_counter() - t_ds:.1f}s)", flush=True)
    return rows


def _run_fingerprint_dataset(ds_name: str, cfg: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    nc = cfg.get("nacc", {})
    X, y = load_dataset_v2(ds_name, standardize=True)
    k = int(len(np.unique(y)))
    model = NACC(
        variant="V6",
        opt_mode="hybrid",
        n_partitions=int(nc.get("n_partitions", 24)),
        pop_size=int(nc.get("pop_size", 8)),
        n_iters=int(nc.get("n_iters", 6)),
        lambdas=tuple(float(x) for x in nc.get("lambdas", (0.40, 0.25, 0.25, 0.10))),
        alpha_dissim=float(nc.get("alpha_dissim", 0.50)),
        compute_fingerprint=True,
        fingerprint_levels=(0.2, 0.4, 0.6, 0.8),
    )
    model.fit(X, n_clusters=k, seed=42)
    rel = model.get_reliability()
    print(f"[HeldOut-FP] {ds_name} done", flush=True)
    return ds_name, {
        "group_counts": rel.get("group_counts"),
        "group_proportions": rel.get("group_proportions"),
        "cluster_fingerprint": rel.get("reliability_fingerprint"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "benchmark.yaml"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rob_datasets = list(HELDOUT_ROBUSTNESS_SUBSET)

    raw_dir = ROOT / "results_v2" / "raw"
    batch_dir = raw_dir / "part_a_rob_batches"
    agg_dir = ROOT / "results_v2" / "aggregated"
    raw_dir.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pending = [ds for ds in rob_datasets if not (batch_dir / f"{ds}.csv").exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as ex:
            futs = {ex.submit(_run_rob_dataset, ds, cfg): ds for ds in pending}
            for fut in as_completed(futs):
                ds = futs[fut]
                ds_df = pd.DataFrame(fut.result())
                ds_df.to_csv(batch_dir / f"{ds}.csv", index=False)
                print(f"[HeldOut-Rob] Saved batch checkpoint {ds} ({len(ds_df)} rows)", flush=True)

    frames = [pd.read_csv(batch_dir / f"{ds}.csv") for ds in rob_datasets]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(raw_dir / "heldout_robustness_curves.csv", index=False)

    agg = (
        df.groupby(["dataset", "perturbation", "level", "family", "method"], as_index=False)
        .agg(
            ari_mean=("ari", "mean"),
            ari_std=("ari", "std"),
            nmi_mean=("nmi", "mean"),
            nmi_std=("nmi", "std"),
            silhouette_mean=("silhouette", "mean"),
            mean_stability_mean=("mean_stability", "mean"),
        )
    )
    agg.to_csv(agg_dir / "heldout_robustness_summary.csv", index=False)

    fp_path = raw_dir / "heldout_cluster_fingerprints.json"
    if not fp_path.exists():
        fp_all: Dict[str, Any] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(rob_datasets))) as ex:
            futs = [ex.submit(_run_fingerprint_dataset, ds, cfg) for ds in rob_datasets]
            for fut in as_completed(futs):
                ds_name, res = fut.result()
                fp_all[ds_name] = res
        ordered_fp = {ds: fp_all[ds] for ds in rob_datasets if ds in fp_all}
        fp_path.write_text(json.dumps(ordered_fp, indent=2), encoding="utf-8")

    print(f"[HeldOut-Rob] Complete ({len(df)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
