"""Part C (C1-C4): Validate multi-factor batch, K-estimation, O(n) scalable consensus, and bootstrap coverage."""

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synthetic import generate_synth_batch_shift  # noqa: E402
from data_v2.loader_v2 import DEV_DATASETS, HELDOUT_DATASETS, load_bladderbatch, load_dataset_v2  # noqa: E402
from data_v2.synthetic_batch_v2 import (  # noqa: E402
    generate_synth_block_batch,
    generate_synth_multifactor_batch,
    generate_synth_nonlinear_batch,
)
from src.baselines import GMM3WDCEBaseline, GMMBaseline, KMeansBaseline, SPECBaseline, SpectralBaseline  # noqa: E402
from src.extensions_v2.coverage_bootstrap import _bca_interval  # noqa: E402
from src.extensions_v2.k_estimation import (  # noqa: E402
    NACC_EstK,
    estimate_k_eigengap,
    estimate_k_gap,
    estimate_k_nacc,
    estimate_k_pac,
    estimate_k_silhouette,
)
from src.extensions_v2.multifactor_batch import NACC_C1_MultiBatch  # noqa: E402
from src.extensions_v2.scalable_consensus import NACC_Scalable  # noqa: E402
from src.improvements import NACC_G5_BatchDeconfound  # noqa: E402
from src.nacc import NACC  # noqa: E402
from src.nacc.perturbations import apply_perturbation  # noqa: E402
from src.utils import align_labels, compute_external_metrics  # noqa: E402


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    run_max = 0.0
    for rk, idx in enumerate(order):
        val = min(1.0, (m - rk) * pvals[idx])
        run_max = max(run_max, val)
        adj[idx] = run_max
    return adj.tolist()


def _safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or np.allclose(x, y):
        return 1.0
    try:
        return float(wilcoxon(x, y).pvalue)
    except Exception:
        return 1.0


def run_c1_multifactor_batch(raw_dir: Path, agg_dir: Path) -> Dict[str, Any]:
    """C1: Multi-factor, block, nonlinear batch synthetic + real bladderbatch + clean preservation."""
    rows: List[Dict[str, Any]] = []
    # 1. Batch benchmarks (dev rank-1 + 3 unseen multi-factor/block/nonlinear + real bladderbatch)
    batch_cases = []
    for s in [42, 43, 44, 45, 46]:
        Xr, y, m = generate_synth_batch_shift(seed=43 + s)
        batch_cases.append(("dev_rank1_batch", "synth_batch_shift", s, StandardScaler().fit_transform(Xr), y, np.asarray(m["batch_labels"])))
        Xr, y, m = generate_synth_multifactor_batch(seed=200 + s)
        batch_cases.append(("heldout_multifactor", "synth_multifactor_batch", s, StandardScaler().fit_transform(Xr), y, np.asarray(m["batch_labels"])))
        Xr, y, m = generate_synth_block_batch(seed=300 + s)
        batch_cases.append(("heldout_block", "synth_block_batch", s, StandardScaler().fit_transform(Xr), y, np.asarray(m["batch_labels"])))
        Xr, y, m = generate_synth_nonlinear_batch(seed=400 + s)
        batch_cases.append(("heldout_nonlinear", "synth_nonlinear_batch", s, StandardScaler().fit_transform(Xr), y, np.asarray(m["batch_labels"])))

    bb = load_bladderbatch(standardize=True)
    for s in [42, 43, 44, 45, 46]:
        batch_cases.append(("real_multibatch", "bladderbatch", s, bb["X"], bb["y_cancer"], bb["batch_labels"]))

    for suite, ds, s, X, y, batch_y in batch_cases:
        k = int(len(np.unique(y)))
        models = [
            NACC(variant="V6", opt_mode="hybrid", n_partitions=20, pop_size=6, n_iters=4),
            NACC_G5_BatchDeconfound(n_partitions=20, pop_size=6, n_iters=4),
            NACC_C1_MultiBatch(n_partitions=20, pop_size=6, n_iters=4, enable_pseudobatch_scale=False),
            NACC_C1_MultiBatch(n_partitions=20, pop_size=6, n_iters=4, enable_pseudobatch_scale=True),
        ]
        m_names = ["NACC_V6_hybrid", "NACC_G5_BatchDeconfound", "NACC_C1_SVD_Only", "NACC_C1_MultiBatch"]
        for mname, m in zip(m_names, models):
            m.fit(X, n_clusters=k, seed=s)
            lbl = m.predict_labels()
            rel = m.get_reliability()
            ext = compute_external_metrics(y, lbl)
            ari_b = compute_external_metrics(batch_y, lbl)["ari"]
            mb = rel.get("multifactor_batch", rel.get("batch_deconfound", {}))
            rows.append({
                "suite": suite,
                "dataset": ds,
                "seed": s,
                "method": mname,
                "ari": ext["ari"],
                "nmi": ext["nmi"],
                "ari_batch": ari_b,
                "n_factors_deflated": int(mb.get("n_factors_deflated", int(mb.get("batch_deflated", False)))),
                "pseudobatch_harm": bool(mb.get("pseudobatch_harmonized", False)),
            })

    # 2. Clean non-batch check across 8 dev (excl synth_batch_shift) + 15 held-out (seed 42) for false triggers
    clean_rows: List[Dict[str, Any]] = []
    for split, dlist in [("dev", [d for d in DEV_DATASETS if d != "synth_batch_shift"]), ("heldout", HELDOUT_DATASETS)]:
        for ds in dlist:
            X, y = load_dataset_v2(ds, standardize=True)
            k = int(len(np.unique(y)))
            m_ref = NACC(variant="V6", opt_mode="hybrid", n_partitions=20, pop_size=6, n_iters=4).fit(X, n_clusters=k, seed=42)
            m_c1 = NACC_C1_MultiBatch(n_partitions=20, pop_size=6, n_iters=4).fit(X, n_clusters=k, seed=42)
            mb = m_c1.get_reliability().get("multifactor_batch", {})
            clean_rows.append({
                "split": split,
                "dataset": ds,
                "ari_v6": compute_external_metrics(y, m_ref.predict_labels())["ari"],
                "ari_c1": compute_external_metrics(y, m_c1.predict_labels())["ari"],
                "triggered": bool(mb.get("batch_deflated", False)),
                "n_factors_deflated": int(mb.get("n_factors_deflated", 0)),
            })

    df = pd.DataFrame(rows)
    cdf = pd.DataFrame(clean_rows)
    df.to_csv(raw_dir / "part_c1_multifactor_batch.csv", index=False)
    cdf.to_csv(raw_dir / "part_c1_clean_false_triggers.csv", index=False)

    agg = df.groupby(["suite", "dataset", "method"], as_index=False)[["ari", "nmi", "ari_batch", "n_factors_deflated"]].mean()
    agg.to_csv(agg_dir / "part_c1_summary.csv", index=False)
    return {
        "batch_summary": agg.to_dict(orient="records"),
        "clean_false_trigger_rate_dev": float(cdf[cdf["split"] == "dev"]["triggered"].mean()),
        "clean_false_trigger_rate_heldout": float(cdf[cdf["split"] == "heldout"]["triggered"].mean()),
        "clean_mean_delta_ari": float((cdf["ari_c1"] - cdf["ari_v6"]).mean()),
    }


def _c2_one_dataset(ds: str, split: str) -> Dict[str, Any]:
    X, y = load_dataset_v2(ds, standardize=True)
    k_true = int(len(np.unique(y)))
    k_max = max(8, k_true + 3)

    k_sil, _ = estimate_k_silhouette(X, k_min=2, k_max=k_max, seed=42)
    k_gap, _ = estimate_k_gap(X, k_min=2, k_max=k_max, n_refs=6, seed=42)
    k_pac, _ = estimate_k_pac(X, k_min=2, k_max=k_max, n_partitions=14, seed=42)
    k_eig, _ = estimate_k_eigengap(X, k_min=2, k_max=k_max, n_partitions=14, seed=42)
    k_nacc, _ = estimate_k_nacc(X, k_min=2, k_max=k_max, n_partitions=14, seed=42)

    return {
        "split": split,
        "dataset": ds,
        "k_true": k_true,
        "k_silhouette": k_sil,
        "k_gap": k_gap,
        "k_pac": k_pac,
        "k_eigengap": k_eig,
        "k_nacc": k_nacc,
    }


def _c2_bench_one_ds(ds: str, k_est_nacc: int, k_est_sil: int, k_est_pac: int, seeds: List[int]) -> List[Dict[str, Any]]:
    X, y = load_dataset_v2(ds, standardize=True)
    k_true = int(len(np.unique(y)))
    rows: List[Dict[str, Any]] = []

    for s in seeds:
        specs = [
            ("oracle", k_true, KMeansBaseline()),
            ("oracle", k_true, GMMBaseline()),
            ("oracle", k_true, SpectralBaseline()),
            ("oracle", k_true, GMM3WDCEBaseline(n_partitions=16)),
            ("oracle", k_true, SPECBaseline(n_partitions=16)),
            ("oracle", k_true, NACC(variant="V6", opt_mode="hybrid", n_partitions=20, pop_size=6, n_iters=4)),
            ("estimated_k_sil", k_est_sil, KMeansBaseline()),
            ("estimated_k_sil", k_est_sil, GMMBaseline()),
            ("estimated_k_sil", k_est_sil, SpectralBaseline()),
            ("estimated_k_pac", k_est_pac, GMM3WDCEBaseline(n_partitions=16)),
            ("estimated_k_pac", k_est_pac, SPECBaseline(n_partitions=16)),
            ("estimated_k_nacc", k_est_nacc, NACC(variant="V6", opt_mode="hybrid", n_partitions=20, pop_size=6, n_iters=4)),
        ]
        for k_mode, k_use, model in specs:
            model.fit(X, n_clusters=k_use, seed=s)
            ext = compute_external_metrics(y, model.predict_labels())
            rows.append({
                "dataset": ds,
                "seed": s,
                "k_mode": k_mode,
                "k_used": int(k_use),
                "k_true": int(k_true),
                "method": model.name,
                "ari": ext["ari"],
                "nmi": ext["nmi"],
            })
    return rows


def run_c2_k_estimation(raw_dir: Path, agg_dir: Path, workers: int) -> Dict[str, Any]:
    """C2: K-recovery across all 23 datasets + Oracle vs Estimated-K benchmark on 15 held-out datasets."""
    k_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_c2_one_dataset, ds, "dev") for ds in DEV_DATASETS] + [
            ex.submit(_c2_one_dataset, ds, "heldout") for ds in HELDOUT_DATASETS
        ]
        for f in as_completed(futs):
            k_rows.append(f.result())

    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(raw_dir / "part_c2_k_estimates.csv", index=False)

    est_cols = ["k_silhouette", "k_gap", "k_pac", "k_eigengap", "k_nacc"]
    rec_rows = []
    for split_lbl, sub in [("dev", k_df[k_df["split"] == "dev"]), ("heldout", k_df[k_df["split"] == "heldout"]), ("combined", k_df)]:
        for col in est_cols:
            exact = float((sub[col] == sub["k_true"]).mean())
            within1 = float((np.abs(sub[col] - sub["k_true"]) <= 1).mean())
            mae = float(np.abs(sub[col] - sub["k_true"]).mean())
            rec_rows.append({
                "split": split_lbl,
                "estimator": col,
                "n_datasets": len(sub),
                "exact_recovery_rate": exact,
                "within1_rate": within1,
                "mae": mae,
            })
    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv(agg_dir / "part_c2_k_recovery.csv", index=False)

    # Re-run benchmark under Oracle vs Estimated K on all 15 held-out datasets x 5 seeds
    held_k = k_df[k_df["split"] == "heldout"].set_index("dataset")
    b_rows: List[Dict[str, Any]] = []
    seeds = [42, 43, 44, 45, 46]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                _c2_bench_one_ds,
                ds,
                int(held_k.loc[ds, "k_nacc"]),
                int(held_k.loc[ds, "k_silhouette"]),
                int(held_k.loc[ds, "k_pac"]),
                seeds,
            )
            for ds in HELDOUT_DATASETS
        ]
        for f in as_completed(futs):
            b_rows.extend(f.result())

    b_df = pd.DataFrame(b_rows)
    b_df.to_csv(raw_dir / "part_c2_oracle_vs_estk_runs.csv", index=False)
    b_agg = b_df.groupby(["method", "k_mode"], as_index=False)[["ari", "nmi"]].mean()
    b_agg.to_csv(agg_dir / "part_c2_oracle_vs_estk_summary.csv", index=False)
    return {
        "k_recovery": rec_rows,
        "oracle_vs_estk": b_agg.to_dict(orient="records"),
    }


def run_c3_scalable_consensus(raw_dir: Path, agg_dir: Path) -> Dict[str, Any]:
    """C3: Scaling benchmark up to n=20,000 + exact-vs-scalable accuracy comparison."""
    # 1. Accuracy vs Exact NACC_V6_hybrid on 6 datasets x 5 seeds
    acc_datasets = ["wdbc", "dermatology", "ovarian", "parkinsons", "synth_highdim_tnoise", "synth_imbalanced_omics"]
    acc_rows: List[Dict[str, Any]] = []
    for ds in acc_datasets:
        X, y = load_dataset_v2(ds, standardize=True)
        k = int(len(np.unique(y)))
        for s in [42, 43, 44, 45, 46]:
            m_ex = NACC(variant="V6", opt_mode="hybrid", n_partitions=20, pop_size=6, n_iters=4).fit(X, n_clusters=k, seed=s)
            m_sc = NACC_Scalable(n_partitions=20, pop_size=6, n_iters=4).fit(X, n_clusters=k, seed=s)
            e_ex = compute_external_metrics(y, m_ex.predict_labels())
            e_sc = compute_external_metrics(y, m_sc.predict_labels())
            acc_rows.append({
                "dataset": ds,
                "seed": s,
                "ari_exact": e_ex["ari"],
                "ari_scalable": e_sc["ari"],
                "nmi_exact": e_ex["nmi"],
                "nmi_scalable": e_sc["nmi"],
                "rt_exact": m_ex.runtime_sec_,
                "rt_scalable": m_sc.runtime_sec_,
            })

    acc_df = pd.DataFrame(acc_rows)
    acc_df.to_csv(raw_dir / "part_c3_accuracy_vs_exact.csv", index=False)

    # 2. Scaling against n up to n=20,000 (p=50, K=4)
    scale_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(123)
    for n in [100, 250, 500, 1000, 2500, 5000, 10000, 20000]:
        p, k = 50, 4
        counts = [n // k] * k
        counts[0] += n - sum(counts)
        centers = rng.normal(0.0, 2.2, size=(k, 20))
        X_sig = np.vstack([centers[c] + rng.normal(0.0, 0.8, size=(counts[c], 20)) for c in range(k)])
        X_n = rng.normal(0.0, 1.0, size=(n, p - 20))
        X = StandardScaler().fit_transform(np.hstack([X_sig, X_n]))
        y = np.concatenate([np.full(counts[c], c, dtype=int) for c in range(k)])

        # Exact O(n^2) only up to n=2500
        if n <= 2500:
            tracemalloc.start()
            t0 = time.perf_counter()
            m_ex = NACC(variant="V6", opt_mode="hybrid", n_partitions=16, pop_size=6, n_iters=3).fit(X, n_clusters=k, seed=42)
            dt_ex = float(time.perf_counter() - t0)
            _, peak_ex = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            ari_ex = compute_external_metrics(y, m_ex.predict_labels())["ari"]
            scale_rows.append({"n": n, "method": "NACC_V6_Exact", "runtime_sec": dt_ex, "peak_mem_mb": peak_ex / (1024**2), "ari": ari_ex})

        tracemalloc.start()
        t0 = time.perf_counter()
        m_sc = NACC_Scalable(n_partitions=16, pop_size=6, n_iters=3).fit(X, n_clusters=k, seed=42)
        dt_sc = float(time.perf_counter() - t0)
        _, peak_sc = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ari_sc = compute_external_metrics(y, m_sc.predict_labels())["ari"]
        scale_rows.append({"n": n, "method": "NACC_Scalable", "runtime_sec": dt_sc, "peak_mem_mb": peak_sc / (1024**2), "ari": ari_sc})
        print(f"[C3] n={n:5d} | scalable={dt_sc:.2f}s ({peak_sc/(1024**2):.1f} MB, ARI={ari_sc:.3f})", flush=True)

    scale_df = pd.DataFrame(scale_rows)
    scale_df.to_csv(raw_dir / "part_c3_scaling.csv", index=False)
    return {
        "mean_ari_exact": float(acc_df["ari_exact"].mean()),
        "mean_ari_scalable": float(acc_df["ari_scalable"].mean()),
        "mean_delta_ari": float((acc_df["ari_scalable"] - acc_df["ari_exact"]).mean()),
        "max_n_tested": 20000,
    }


def _c4_mc_trial(n: int, sigma: float, rep_id: int, theta_true: Dict[int, float]) -> List[Dict[str, Any]]:
    """Run one Monte Carlo trial comparing G7 fixed-fit percentile vs refit percentile vs refit BCa."""
    rng = np.random.default_rng(10000 + n * 17 + int(round(sigma * 100)) * 31 + rep_id)
    p = 20
    counts = [n // 3, n // 3, n - 2 * (n // 3)]
    c0 = np.zeros(p); c0[:6] = 2.6
    c1 = np.zeros(p); c1[6:12] = 1.9
    c2 = np.zeros(p); c2[6:12] = 0.6; c2[12:18] = 1.2
    X = np.vstack([
        c0 + rng.normal(0.0, 0.55 * sigma, size=(counts[0], p)),
        c1 + rng.normal(0.0, 0.85 * sigma, size=(counts[1], p)),
        c2 + rng.normal(0.0, 1.25 * sigma, size=(counts[2], p)),
    ])
    X = StandardScaler().fit_transform(X)

    # Fast deterministic KMeans(k=3) clustering probe matching perturbation-retention definition
    def fit_fn(Xm: np.ndarray, sd: int) -> np.ndarray:
        return KMeans(n_clusters=3, n_init=5, max_iter=80, random_state=sd).fit_predict(Xm).astype(int)

    clean_lbl = fit_fn(X, 42)
    # Align observed clean clusters to canonical centers (0=tight, 1=med, 2=fragile) via first 18 dims
    centroids = np.vstack([X[clean_lbl == c].mean(axis=0) for c in range(3)])
    true_centers = np.vstack([c0, c1, c2])
    # Map clean_lbl to canonical cluster index by Euclidean center proximity
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    ri, ci = linear_sum_assignment(cdist(centroids, true_centers))
    cmap = {int(r): int(c) for r, c in zip(ri, ci)}
    clean_lbl = np.array([cmap[int(l)] for l in clean_lbl], dtype=int)

    # 1. Fixed-fit G7 percentile bootstrap (no refit) under additive_noise lvl=0.4
    Xp_obs, _, _ = apply_perturbation(X, "additive_noise", 0.40, seed=500 + rep_id)
    pert_obs = align_labels(clean_lbl, fit_fn(Xp_obs, 500 + rep_id))
    B_boot = 80
    boot_idx_mat = rng.integers(0, n, size=(B_boot, n))

    # 2. Refit bootstrap replicates (cluster-stratified)
    c_idx = {c: np.where(clean_lbl == c)[0] for c in range(3)}
    refit_vals = {c: np.zeros(B_boot, dtype=np.float64) for c in range(3)}
    point_est = {}
    for c in range(3):
        inter_obs = np.sum((clean_lbl == c) & (pert_obs == c))
        union_obs = np.sum((clean_lbl == c) | (pert_obs == c))
        point_est[c] = float(inter_obs / union_obs) if union_obs > 0 else 0.0

    for b in range(B_boot):
        b_idx = np.concatenate([rng.choice(c_idx[c], size=len(c_idx[c]), replace=True) for c in range(3)])
        Xb = X[b_idx]
        lbl_bc = align_labels(clean_lbl[b_idx], fit_fn(Xb, 1000 + b))
        Xbp, _, _ = apply_perturbation(Xb, "additive_noise", 0.40, seed=2000 + b)
        lbl_bp = align_labels(lbl_bc, fit_fn(Xbp, 2000 + b))
        for c in range(3):
            u = int(np.sum((lbl_bc == c) | (lbl_bp == c)))
            i = int(np.sum((lbl_bc == c) & (lbl_bp == c)))
            refit_vals[c][b] = float(i / u) if u > 0 else 0.0

    # Grouped jackknife (g=8) for BCa acceleration
    folds = np.array_split(np.arange(n), 8)
    jack_vals = {c: np.zeros(len(folds), dtype=np.float64) for c in range(3)}
    for j_idx, drop in enumerate(folds):
        keep = np.ones(n, dtype=bool)
        keep[drop] = False
        Xj = X[keep]
        lbl_jc = align_labels(clean_lbl[keep], fit_fn(Xj, 3000 + j_idx))
        Xjp, _, _ = apply_perturbation(Xj, "additive_noise", 0.40, seed=4000 + j_idx)
        lbl_jp = align_labels(lbl_jc, fit_fn(Xjp, 4000 + j_idx))
        for c in range(3):
            u = int(np.sum((lbl_jc == c) | (lbl_jp == c)))
            i = int(np.sum((lbl_jc == c) & (lbl_jp == c)))
            jack_vals[c][j_idx] = float(i / u) if u > 0 else 0.0

    out_rows = []
    for c in range(3):
        theta = theta_true[c]
        # Fixed-fit G7
        cc = (clean_lbl == c)
        cp = (pert_obs == c)
        b_i = np.sum((cc & cp)[boot_idx_mat], axis=1)
        b_u = np.sum((cc | cp)[boot_idx_mat], axis=1)
        ff_vals = np.where(b_u > 0, b_i / np.maximum(b_u, 1), 0.0)
        lo_ff, hi_ff = np.quantile(ff_vals, [0.025, 0.975])

        # Refit percentile
        lo_rp, hi_rp = np.quantile(refit_vals[c], [0.025, 0.975])
        # Refit BCa
        lo_bca, hi_bca = _bca_interval(point_est[c], refit_vals[c], jack_vals[c])

        for mname, lo, hi in [
            ("G7_FixedFit_Percentile", float(lo_ff), float(hi_ff)),
            ("Refit_Percentile", float(lo_rp), float(hi_rp)),
            ("Refit_BCa", float(lo_bca), float(hi_bca)),
        ]:
            out_rows.append({
                "n": n,
                "sigma": sigma,
                "rep": rep_id,
                "cluster": c,
                "method": mname,
                "theta_true": theta,
                "point_est": point_est[c],
                "ci_low": lo,
                "ci_high": hi,
                "width": hi - lo,
                "covered": bool(lo <= theta <= hi),
            })
    return out_rows


def run_c4_coverage_study(raw_dir: Path, agg_dir: Path, workers: int) -> Dict[str, Any]:
    """C4: Monte Carlo coverage study across n in {60, 120, 240} and sigma in {0.5, 0.8, 1.2}."""
    # First estimate population retention theta_true(n, sigma, cluster) over N_pop=400 independent DGP draws
    theta_map: Dict[tuple[int, float], Dict[int, float]] = {}
    for n in [60, 120, 240]:
        for sigma in [0.5, 0.8, 1.2]:
            rng = np.random.default_rng(777 + n + int(round(sigma * 100)))
            p = 20
            counts = [n // 3, n // 3, n - 2 * (n // 3)]
            c0 = np.zeros(p); c0[:6] = 2.6
            c1 = np.zeros(p); c1[6:12] = 1.9
            c2 = np.zeros(p); c2[6:12] = 0.6; c2[12:18] = 1.2
            true_centers = np.vstack([c0, c1, c2])
            from scipy.optimize import linear_sum_assignment
            from scipy.spatial.distance import cdist

            rets = {0: [], 1: [], 2: []}
            for draw in range(400):
                X = np.vstack([
                    c0 + rng.normal(0.0, 0.55 * sigma, size=(counts[0], p)),
                    c1 + rng.normal(0.0, 0.85 * sigma, size=(counts[1], p)),
                    c2 + rng.normal(0.0, 1.25 * sigma, size=(counts[2], p)),
                ])
                X = StandardScaler().fit_transform(X)
                cl = KMeans(n_clusters=3, n_init=5, max_iter=80, random_state=42).fit_predict(X)
                cents = np.vstack([X[cl == c].mean(axis=0) for c in range(3)])
                ri, ci = linear_sum_assignment(cdist(cents, true_centers))
                cmap = {int(r): int(c) for r, c in zip(ri, ci)}
                cl = np.array([cmap[int(l)] for l in cl], dtype=int)

                Xp, _, _ = apply_perturbation(X, "additive_noise", 0.40, seed=90000 + draw)
                pl = align_labels(cl, KMeans(n_clusters=3, n_init=5, max_iter=80, random_state=90000 + draw).fit_predict(Xp))
                for c in range(3):
                    u = int(np.sum((cl == c) | (pl == c)))
                    i = int(np.sum((cl == c) & (pl == c)))
                    rets[c].append(float(i / u) if u > 0 else 0.0)
            theta_map[(n, sigma)] = {c: float(np.mean(rets[c])) for c in range(3)}

    n_reps = 60
    mc_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_c4_mc_trial, n, sigma, r, theta_map[(n, sigma)])
            for n in [60, 120, 240]
            for sigma in [0.5, 0.8, 1.2]
            for r in range(n_reps)
        ]
        for f in as_completed(futs):
            mc_rows.extend(f.result())

    mc_df = pd.DataFrame(mc_rows)
    mc_df.to_csv(raw_dir / "part_c4_coverage_mc.csv", index=False)

    cov_cell = mc_df.groupby(["method", "n", "sigma"], as_index=False).agg(
        coverage=("covered", "mean"),
        mean_width=("width", "mean"),
    )
    cov_overall = mc_df.groupby("method", as_index=False).agg(
        coverage=("covered", "mean"),
        mean_width=("width", "mean"),
    )
    cov_cell.to_csv(agg_dir / "part_c4_coverage_by_cell.csv", index=False)
    cov_overall.to_csv(agg_dir / "part_c4_coverage_overall.csv", index=False)
    return {
        "overall": cov_overall.to_dict(orient="records"),
        "n_trials_per_cell": n_reps,
        "total_intervals_per_method": int(len(mc_df) // 3),
    }


def make_part_c_figures(raw_dir: Path, agg_dir: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

    # Fig C1: Multi-factor & real bladderbatch ARI comparison
    c1 = pd.read_csv(agg_dir / "part_c1_summary.csv")
    piv = c1.pivot(index="dataset", columns="method", values="ari")
    ax = piv.plot(kind="bar", figsize=(9.2, 4.4))
    ax.set_ylabel("Mean ARI")
    ax.set_title("C1: Multi-Factor, Block, Nonlinear & Real Bladder Batch Deconfounding")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_c1_multifactor_batch.png")
    plt.close()

    # Fig C2: K-recovery rate & Oracle vs Estimated K
    c2_rec = pd.read_csv(agg_dir / "part_c2_k_recovery.csv")
    c2_comb = c2_rec[c2_rec["split"] == "combined"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].bar(c2_comb["estimator"], c2_comb["exact_recovery_rate"], color="#2b6cb0", label="Exact K")
    axes[0].bar(c2_comb["estimator"], c2_comb["within1_rate"], color="#90cdf4", alpha=0.45, label="Within ±1")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("C2: K-Recovery Rate (Combined n=23 datasets)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    c2_b = pd.read_csv(agg_dir / "part_c2_oracle_vs_estk_summary.csv")
    c2_p = c2_b.pivot(index="method", columns="k_mode", values="ari")
    c2_p.plot(kind="bar", ax=axes[1])
    axes[1].set_title("C2: Held-Out ARI (Oracle K vs. Estimated K)")
    axes[1].set_ylabel("Mean ARI")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_c2_k_estimation.png")
    plt.close()

    # Fig C3: Scaling runtime & memory up to n=20,000
    c3 = pd.read_csv(raw_dir / "part_c3_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    for m, grp in c3.groupby("method"):
        g = grp.sort_values("n")
        axes[0].plot(g["n"], g["runtime_sec"], marker="o", label=m)
        axes[1].plot(g["n"], g["peak_mem_mb"], marker="s", label=m)
    for ax, ttl, yl in [(axes[0], "C3: Runtime vs. Sample Size n", "Runtime (s)"), (axes[1], "C3: Peak Memory vs. Sample Size n", "Peak Memory (MB)")]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Sample Size n")
        ax.set_ylabel(yl)
        ax.set_title(ttl)
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_c3_scaling_n.png")
    plt.close()

    # Fig C4: Empirical 95% CI coverage vs nominal 0.95
    c4 = pd.read_csv(agg_dir / "part_c4_coverage_by_cell.csv")
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for m, grp in c4.groupby("method"):
        g = grp.groupby("n", as_index=False)["coverage"].mean()
        ax.plot(g["n"], g["coverage"], marker="o", linewidth=2.0, label=m)
    ax.axhline(0.95, color="black", linestyle="--", label="Nominal 0.95")
    ax.set_xlabel("Sample Size n")
    ax.set_ylabel("Empirical 95% CI Coverage")
    ax.set_title("C4: Monte Carlo Empirical Coverage of Bootstrap Reliability CIs")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_c4_coverage_mc.png")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    raw_dir = ROOT / "results_v2" / "raw"
    agg_dir = ROOT / "results_v2" / "aggregated"
    fig_dir = ROOT / "results_v2" / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    res_c1 = run_c1_multifactor_batch(raw_dir, agg_dir)
    print("[Part C] C1 done", flush=True)
    res_c2 = run_c2_k_estimation(raw_dir, agg_dir, workers=args.workers)
    print("[Part C] C2 done", flush=True)
    res_c3 = run_c3_scalable_consensus(raw_dir, agg_dir)
    print("[Part C] C3 done", flush=True)
    res_c4 = run_c4_coverage_study(raw_dir, agg_dir, workers=args.workers)
    print("[Part C] C4 done", flush=True)

    make_part_c_figures(raw_dir, agg_dir, fig_dir)
    summary = {
        "c1": res_c1,
        "c2": res_c2,
        "c3": res_c3,
        "c4": res_c4,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (agg_dir / "part_c_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Part C] All C1-C4 complete in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
