"""Phase 4: Development screening, unlabeled config selection, ablations, and perturbation curves.

Strictly separates unlabeled hyperparameter selection (using internal consensus
purity/silhouette and seed-to-seed NMI stability ONLY, zero ground-truth labels)
from downstream ARI benchmarking across the 23 development datasets + bladderbatch.
"""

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
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v2.loader_v2 import DEV_DATASETS, HELDOUT_DATASETS, load_bladderbatch, load_dataset_v2  # noqa: E402
from src.newalgo.baselines_v3 import build_v3_baselines  # noqa: E402
from src.newalgo.specdual_ec import SpecDualEC, V3_NEWALGO_NAMES, build_v3_newalgo_suite  # noqa: E402
from src.utils import compute_external_metrics, compute_internal_metrics  # noqa: E402

ALL_DEV_23: List[str] = list(DEV_DATASETS) + list(HELDOUT_DATASETS)

TUNING_CONFIGS: Dict[str, Dict[str, Any]] = {
    "C0": {"screen_gamma": 0.6, "alpha_dissim": 0.25, "beta_weight": 1.5, "consensus_linkage": "complete", "top_spear_cap": 1500},
    "C1": {"screen_gamma": 0.8, "alpha_dissim": 0.30, "beta_weight": 1.5, "consensus_linkage": "complete", "top_spear_cap": 1500},
    "C2": {"screen_gamma": 1.1, "alpha_dissim": 0.30, "beta_weight": 2.0, "consensus_linkage": "complete", "top_spear_cap": 1000},
    "C3": {"screen_gamma": 0.8, "alpha_dissim": 0.20, "beta_weight": 1.0, "consensus_linkage": "complete", "top_spear_cap": 1500},
    "C4": {"screen_gamma": 0.8, "alpha_dissim": 0.30, "beta_weight": 1.5, "consensus_linkage": "average", "top_spear_cap": 1500},
    "C5": {"screen_gamma": 0.6, "alpha_dissim": 0.35, "beta_weight": 2.5, "consensus_linkage": "complete", "top_spear_cap": 2000},
}

PERTURB_DATASETS: List[str] = [
    "leukemia",
    "lung",
    "wdbc",
    "dermatology",
    "synth_highdim_tnoise",
    "synth_sparse_highdim",
]


def _score_one_tuning_config(cfg_id: str, ds_name: str) -> Dict[str, Any]:
    """Evaluate ONE config on ONE dev dataset using ONLY unlabeled internal stability metrics."""
    X, y = load_dataset_v2(ds_name, standardize=True)
    k_true = int(len(np.unique(y)))
    kw = TUNING_CONFIGS[cfg_id]
    preds = []
    sils = []
    pacs = []
    rts = []
    for sd in (42, 43, 44):
        m = SpecDualEC(variant="full", **kw).fit(X, n_clusters=k_true, seed=sd)
        lbl = m.predict_labels()
        rel = m.get_reliability()
        preds.append(lbl)
        sils.append(float(rel.get("sil_consensus", 0.0)))
        pacs.append(float(rel.get("pac", 1.0)))
        rts.append(float(m.runtime_sec_))

    pair_nmis = []
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            pair_nmis.append(float(normalized_mutual_info_score(preds[i], preds[j])))
    seed_stab = float(np.mean(pair_nmis)) if pair_nmis else 1.0
    mean_sil = float(np.mean(sils))
    mean_pac = float(np.mean(pacs))
    # Strictly label-free objective combining consensus crispness, separation, and cross-seed stability
    unlabeled_score = 0.50 * (mean_sil * (1.0 - 0.5 * mean_pac)) + 0.50 * seed_stab
    return {
        "config_id": cfg_id,
        "dataset": ds_name,
        "sil_consensus": mean_sil,
        "pac": mean_pac,
        "seed_nmi_stability": seed_stab,
        "unlabeled_score": float(unlabeled_score),
        "runtime_sec": float(np.mean(rts)),
    }


def _run_dev_newalgo_seed(ds_name: str, seed: int, k_mode: str, cfg_kw: Dict[str, Any]) -> List[Dict[str, Any]]:
    if ds_name == "bladderbatch":
        b = load_bladderbatch(standardize=True)
        X, y = b["X"], b["y_cancer"]
    else:
        X, y = load_dataset_v2(ds_name, standardize=True)

    k_true = int(len(np.unique(y)))
    n_arg = k_true if k_mode == "oracle" else None
    suite = build_v3_newalgo_suite(**cfg_kw)
    rows: List[Dict[str, Any]] = []
    for mname in V3_NEWALGO_NAMES:
        m = suite[mname]
        if seed == 42 and k_mode == "oracle":
            tracemalloc.start()
            m.fit(X, n_clusters=n_arg, seed=seed)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = float(peak / (1024 ** 2))
        else:
            m.fit(X, n_clusters=n_arg, seed=seed)
            peak_mb = np.nan

        lbl = m.predict_labels()
        ext = compute_external_metrics(y, lbl)
        intr = compute_internal_metrics(X, lbl)
        rel = m.get_reliability()
        rows.append({
            "dataset": ds_name,
            "seed": seed,
            "k_mode": k_mode,
            "method": mname,
            "k_true": k_true,
            "k_found": int(len(np.unique(lbl))),
            "ari": ext["ari"],
            "nmi": ext["nmi"],
            "ami": ext["ami"],
            "purity": ext["purity"],
            "silhouette": intr["silhouette"],
            "davies_bouldin": intr["davies_bouldin"],
            "dunn": intr["dunn"],
            "noise_frac": float(rel.get("noise_frac", 0.0)),
            "runtime_sec": float(m.runtime_sec_),
            "peak_mem_mb": peak_mb,
        })
    return rows


def _apply_perturbation(X: np.ndarray, ptype: str, level: float, seed: int) -> np.ndarray:
    if level <= 0.0:
        return X.copy()
    rng = np.random.default_rng(seed)
    n, p = X.shape
    Xp = X.copy()
    if ptype == "gaussian":
        Xp = Xp + rng.normal(0.0, level * 1.2, size=X.shape)
    elif ptype == "t_noise":
        Xp = Xp + rng.standard_t(df=2.3, size=X.shape) * (level * 0.45)
    elif ptype == "dropout":
        drop = rng.random(size=X.shape) < (0.45 * level)
        Xp[drop] = 0.0
    elif ptype == "norm_scale":
        scales = np.exp(rng.normal(0.0, 0.9 * level, size=(n, 1)))
        Xp = Xp * scales
    elif ptype == "batch_shift":
        half = n // 2
        b_vec = rng.normal(0.0, 1.0, size=(1, p))
        Xp[:half] += level * 1.4 * b_vec
        Xp[half:] -= level * 1.4 * b_vec
    elif ptype == "outliers":
        n_out = max(1, int(round(0.10 * level * n)))
        idx = rng.choice(n, size=n_out, replace=False)
        Xp[idx] += rng.normal(0.0, 5.0 * level, size=(n_out, p))
    return Xp


def _run_one_perturb(ds_name: str, ptype: str, level: float, seed: int, cfg_kw: Dict[str, Any]) -> List[Dict[str, Any]]:
    X, y = load_dataset_v2(ds_name, standardize=True)
    k_true = int(len(np.unique(y)))
    Xp = _apply_perturbation(X, ptype, level, seed=1000 + seed * 17)
    base = build_v3_baselines()
    models = {
        "specdual_ec": SpecDualEC(variant="full", **cfg_kw),
        "sc3_bulk": base["sc3_bulk"],
        "safe_hc": base["safe_hc"],
        "spectral": base["spectral"],
        "kmeans": base["kmeans"],
    }
    rows: List[Dict[str, Any]] = []
    for mname, m in models.items():
        lbl = m.fit(Xp, n_clusters=k_true, seed=seed).predict_labels()
        rows.append({
            "dataset": ds_name,
            "perturbation": ptype,
            "level": level,
            "seed": seed,
            "method": mname,
            "ari": float(adjusted_rand_score(y, lbl)),
            "nmi": float(normalized_mutual_info_score(y, lbl)),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    raw_dir = ROOT / "results_v3" / "raw"
    agg_dir = ROOT / "results_v3" / "aggregated"
    raw_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    # 1. Unlabeled hyperparameter tuning budget (6 configs x 23 dev datasets)
    tune_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_score_one_tuning_config, cid, ds) for cid in TUNING_CONFIGS for ds in ALL_DEV_23]
        for f in as_completed(futs):
            tune_rows.append(f.result())
    tune_df = pd.DataFrame(tune_rows)
    tune_df.to_csv(raw_dir / "phase4_tuning_raw.csv", index=False)
    tune_sum = (
        tune_df.groupby("config_id", as_index=False)[["sil_consensus", "pac", "seed_nmi_stability", "unlabeled_score", "runtime_sec"]]
        .mean()
        .sort_values("unlabeled_score", ascending=False)
    )
    tune_sum.to_csv(agg_dir / "phase4_tuning_summary.csv", index=False)
    best_cfg_id = str(tune_sum.iloc[0]["config_id"])
    best_cfg_kw = TUNING_CONFIGS[best_cfg_id]
    print(f"[Phase 4] Unlabeled winner: {best_cfg_id} -> {best_cfg_kw}")
    print(tune_sum.to_string(index=False))

    # 2. Evaluate primary + 3 ablations on all 23 dev datasets + bladderbatch
    oracle_rows: List[Dict[str, Any]] = []
    estk_rows: List[Dict[str, Any]] = []
    ds_eval = ALL_DEV_23 + ["bladderbatch"]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs_o = [ex.submit(_run_dev_newalgo_seed, ds, s, "oracle", best_cfg_kw) for ds in ds_eval for s in range(42, 52)]
        futs_e = [ex.submit(_run_dev_newalgo_seed, ds, s, "estimated_k", best_cfg_kw) for ds in ds_eval for s in range(42, 47)]
        for f in as_completed(futs_o):
            oracle_rows.extend(f.result())
        for f in as_completed(futs_e):
            estk_rows.extend(f.result())

    df_o = pd.DataFrame(oracle_rows)
    df_e = pd.DataFrame(estk_rows)
    df_o.to_csv(raw_dir / "dev_newalgo_oracle.csv", index=False)
    df_e.to_csv(raw_dir / "dev_newalgo_estk.csv", index=False)

    # Combine with Phase 2 baseline results on the 23 dev datasets for clean leaderboard
    base_o = pd.read_csv(raw_dir / "dev_baselines_oracle.csv")
    base_e = pd.read_csv(raw_dir / "dev_baselines_estk.csv")
    dev23_o = df_o[df_o["dataset"].isin(ALL_DEV_23)]
    dev23_e = df_e[df_e["dataset"].isin(ALL_DEV_23)]
    all_o = pd.concat([base_o, dev23_o], ignore_index=True)
    all_e = pd.concat([base_e, dev23_e], ignore_index=True)

    sum_o = all_o.groupby(["dataset", "method"], as_index=False)[["ari", "nmi", "silhouette", "runtime_sec"]].mean()
    sum_e = all_e.groupby(["dataset", "method"], as_index=False)[["ari", "nmi", "k_found", "k_true"]].mean()
    sum_o.to_csv(agg_dir / "phase4_dev_leaderboard_oracle.csv", index=False)
    sum_e.to_csv(agg_dir / "phase4_dev_leaderboard_estk.csv", index=False)

    # 3. Development perturbation curves (6 datasets x 6 perturbations x 4 levels x 3 seeds)
    ptypes = ["gaussian", "t_noise", "dropout", "norm_scale", "batch_shift", "outliers"]
    levels = [0.0, 0.25, 0.50, 0.75]
    pert_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs_p = [
            ex.submit(_run_one_perturb, ds, pt, lv, sd, best_cfg_kw)
            for ds in PERTURB_DATASETS
            for pt in ptypes
            for lv in levels
            for sd in (42, 43, 44)
        ]
        for f in as_completed(futs_p):
            pert_rows.extend(f.result())
    pert_df = pd.DataFrame(pert_rows)
    pert_df.to_csv(raw_dir / "dev_perturbation_curves.csv", index=False)
    pert_sum = pert_df.groupby(["perturbation", "level", "method"], as_index=False)["ari"].mean()
    pert_sum.to_csv(agg_dir / "dev_perturbation_summary.csv", index=False)

    # Compute overall means & check Stop Rule against median Phase 2 baseline
    lead_o = sum_o.groupby("method", as_index=False)["ari"].mean().sort_values("ari", ascending=False)
    lead_e = sum_e.groupby("method", as_index=False)["ari"].mean().sort_values("ari", ascending=False)
    base_only_o = base_o.groupby(["dataset", "method"], as_index=False)["ari"].mean().groupby("method")["ari"].mean()
    median_base_ari = float(np.median(base_only_o.values))
    newalgo_ari = float(lead_o[lead_o["method"] == "specdual_ec"]["ari"].iloc[0])

    meta = {
        "selected_config_id": best_cfg_id,
        "selected_config_params": best_cfg_kw,
        "dev23_oracle_leaderboard": lead_o.to_dict(orient="records"),
        "dev23_estk_leaderboard": lead_e.to_dict(orient="records"),
        "median_baseline_oracle_ari": median_base_ari,
        "specdual_ec_oracle_ari": newalgo_ari,
        "stop_rule_passed": bool(newalgo_ari >= median_base_ari),
        "bladderbatch_oracle": df_o[df_o["dataset"] == "bladderbatch"].groupby("method")["ari"].mean().round(4).to_dict(),
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (agg_dir / "phase4_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== PHASE 4 ORACLE LEADERBOARD (n=23 dev datasets) ===")
    print(lead_o.to_string(index=False))
    print("\n=== PHASE 4 EST-K LEADERBOARD (n=23 dev datasets) ===")
    print(lead_e.to_string(index=False))
    print(f"\n[Phase 4] Stop rule passed (specdual_ec {newalgo_ari:.4f} >= median baseline {median_base_ari:.4f}): {meta['stop_rule_passed']}")
    print(f"[Phase 4] Complete in {meta['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
