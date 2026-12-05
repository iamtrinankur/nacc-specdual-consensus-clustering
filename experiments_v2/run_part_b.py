"""Part B (Tasks B2-B4): Evaluate frozen NACC_Auto on held-out clean, held-out stress, unseen stress regimes, and real bladderbatch."""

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v2.loader_v2 import HELDOUT_DATASETS, HELDOUT_ROBUSTNESS_SUBSET, load_bladderbatch, load_dataset_v2  # noqa: E402
from data_v2.synthetic_v2 import generate_synth_highdim_tnoise  # noqa: E402
from data_v2.synthetic_batch_v2 import (  # noqa: E402
    generate_synth_block_batch,
    generate_synth_multifactor_batch,
    generate_synth_nonlinear_batch,
)
from src.baselines import GMM3WDCEBaseline, KMeansBaseline, SPECBaseline  # noqa: E402
from src.extensions_v2.auto_nacc import NACC_Auto  # noqa: E402
from src.improvements import (  # noqa: E402
    NACC_G4_AdaptiveOutlier,
    NACC_G5_BatchDeconfound,
    NACC_G6_Pareto,
    NACC_G7_BootstrapFP,
)
from src.nacc import NACC  # noqa: E402
from src.nacc.perturbations import apply_perturbation  # noqa: E402
from src.utils import compute_external_metrics, compute_internal_metrics  # noqa: E402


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


def _eval_heldout_clean(ds_name: str, seed: int, nc: Dict[str, Any]) -> List[Dict[str, Any]]:
    X, y = load_dataset_v2(ds_name, standardize=True)
    k = int(len(np.unique(y)))
    n_part = int(nc.get("n_partitions", 24))
    pop_size = int(nc.get("pop_size", 8))
    n_iters = int(nc.get("n_iters", 6))
    alpha = float(nc.get("alpha_dissim", 0.5))

    models = [
        KMeansBaseline(),
        GMM3WDCEBaseline(n_partitions=20),
        SPECBaseline(n_partitions=20),
        NACC(variant="V6", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
        NACC_G6_Pareto(n_partitions=n_part, alpha_dissim=alpha),
        NACC_G5_BatchDeconfound(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
        NACC_G4_AdaptiveOutlier(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
        NACC_Auto(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
    ]
    rows: List[Dict[str, Any]] = []
    for m in models:
        t0 = time.perf_counter()
        m.fit(X, n_clusters=k, seed=seed)
        dt = float(time.perf_counter() - t0)
        lbl = m.predict_labels()
        rel = m.get_reliability()
        ext = compute_external_metrics(y, lbl)
        inte = compute_internal_metrics(X, lbl)
        gp = rel.get("group_proportions", {})
        diag = rel.get("regime_diagnosis", {})
        rows.append({
            "dataset": ds_name,
            "seed": seed,
            "method": m.name,
            "ari": ext["ari"],
            "nmi": ext["nmi"],
            "purity": ext["purity"],
            "silhouette": inte["silhouette"],
            "core_frac": gp.get("Core", np.nan),
            "runtime_sec": dt,
            "auto_regime": diag.get("regime", ""),
            "auto_g4": bool(diag.get("use_g4", False)),
            "auto_g5": bool(diag.get("use_g5", rel.get("batch_deconfound", {}).get("batch_deflated", False))),
            "auto_g6": bool(diag.get("use_g6", False)),
            "outlier_shielded": int(rel.get("outlier_shielded_count", 0)),
        })
    return rows


def _eval_heldout_stress(ds_name: str, seed: int, nc: Dict[str, Any]) -> List[Dict[str, Any]]:
    X, y = load_dataset_v2(ds_name, standardize=True)
    k = int(len(np.unique(y)))
    n_part, pop_size, n_iters = 20, 6, 4
    alpha = float(nc.get("alpha_dissim", 0.5))
    rows: List[Dict[str, Any]] = []
    for ptype in ("outliers", "batch_effect"):
        for lvl_idx, lvl in enumerate((0.25, 0.50, 0.75)):
            Xp, _, _ = apply_perturbation(X, ptype, level=lvl, seed=seed + 100 * lvl_idx)
            models = [
                KMeansBaseline(),
                GMM3WDCEBaseline(n_partitions=n_part),
                NACC(variant="V6", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
                NACC_G4_AdaptiveOutlier(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
                NACC_G5_BatchDeconfound(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
                NACC_G6_Pareto(n_partitions=n_part, alpha_dissim=alpha),
                NACC_Auto(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
            ]
            for m in models:
                m.fit(Xp, n_clusters=k, seed=seed)
                lbl = m.predict_labels()
                rel = m.get_reliability()
                ext = compute_external_metrics(y, lbl)
                diag = rel.get("regime_diagnosis", {})
                rows.append({
                    "dataset": ds_name,
                    "perturbation": ptype,
                    "level": lvl,
                    "seed": seed,
                    "method": m.name,
                    "ari": ext["ari"],
                    "nmi": ext["nmi"],
                    "auto_regime": diag.get("regime", ""),
                    "auto_g4": bool(diag.get("use_g4", False)),
                    "auto_g5": bool(diag.get("use_g5", False)),
                    "auto_g6": bool(diag.get("use_g6", False)),
                })
    return rows


def _eval_unseen_stress_regimes(nc: Dict[str, Any]) -> pd.DataFrame:
    """Task B3: unseen outlier fractions, unseen batch structures, unseen sparsity levels, and real bladderbatch."""
    n_part, pop_size, n_iters = 20, 6, 4
    alpha = float(nc.get("alpha_dissim", 0.5))
    rows: List[Dict[str, Any]] = []

    def _run_suite(regime_type: str, case_name: str, X: np.ndarray, y: np.ndarray, seed: int, batch_y: np.ndarray | None = None) -> None:
        k = int(len(np.unique(y)))
        models = [
            KMeansBaseline(),
            NACC(variant="V6", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
            NACC_G4_AdaptiveOutlier(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
            NACC_G5_BatchDeconfound(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
            NACC_G6_Pareto(n_partitions=n_part, alpha_dissim=alpha),
            NACC_Auto(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
        ]
        for m in models:
            m.fit(X, n_clusters=k, seed=seed)
            lbl = m.predict_labels()
            rel = m.get_reliability()
            ext = compute_external_metrics(y, lbl)
            ari_batch = compute_external_metrics(batch_y, lbl)["ari"] if batch_y is not None else np.nan
            diag = rel.get("regime_diagnosis", {})
            rows.append({
                "regime_type": regime_type,
                "case": case_name,
                "seed": seed,
                "method": m.name,
                "ari": ext["ari"],
                "nmi": ext["nmi"],
                "ari_batch": ari_batch,
                "auto_regime": diag.get("regime", ""),
            })

    # 1. Unseen outlier fractions: 5%, 10%, 20%, 35% (via custom exact injection) on 4 held-out cohorts
    for ds in ["cns", "mll", "dermatology", "synth_imbalanced_omics"]:
        X, y = load_dataset_v2(ds, standardize=True)
        n, p = X.shape
        col_std = np.where(np.std(X, axis=0) > 1e-8, np.std(X, axis=0), 1.0)
        for frac in [0.05, 0.10, 0.20, 0.35]:
            for s in [42, 43, 44]:
                rng = np.random.default_rng(s + int(frac * 1000))
                Xp = X.copy()
                n_out = max(1, int(round(n * frac)))
                out_idx = rng.choice(n, size=n_out, replace=False)
                signs = rng.choice([-1.0, 1.0], size=(n_out, p))
                Xp[out_idx] = Xp[out_idx] + signs * 4.5 * col_std[None, :]
                _run_suite("unseen_outliers", f"{ds}_frac{frac:.2f}", Xp, y, s)

    # 2. Unseen batch structures (4-batch multi-factor, 3-batch block, nonlinear batch warp)
    for b_name, gen_fn in [
        ("multifactor_4batch", generate_synth_multifactor_batch),
        ("block_3batch", generate_synth_block_batch),
        ("nonlinear_warp_batch", generate_synth_nonlinear_batch),
    ]:
        for s in [42, 43, 44]:
            X_raw, y, meta = gen_fn(seed=200 + s)
            X = StandardScaler().fit_transform(X_raw)
            b_lbl = np.asarray(meta["batch_labels"], dtype=int)
            _run_suite("unseen_batch", b_name, X, y, s, batch_y=b_lbl)

    # 3. Unseen sparsity levels (n_informative in [10, 20, 40, 80] out of p=600)
    for n_inf in [10, 20, 40, 80]:
        for s in [42, 43, 44]:
            X_raw, y, _ = generate_synth_highdim_tnoise(seed=300 + s, n_samples=200, n_features=600, n_informative=n_inf, n_classes=4)
            X = StandardScaler().fit_transform(X_raw)
            _run_suite("unseen_sparsity", f"ninf_{n_inf}", X, y, s)

    # 4. Real batch-confounded cohort: bladderbatch (Leek et al. 2010, 57 x 22,283, 5 batches)
    bb = load_bladderbatch(standardize=True)
    for s in [42, 43, 44, 45, 46]:
        _run_suite("real_batch", "bladderbatch_cancer", bb["X"], bb["y_cancer"], s, batch_y=bb["batch_labels"])

    return pd.DataFrame(rows)


def _eval_heldout_g7_fp(ds_name: str) -> Dict[str, Any]:
    X, y = load_dataset_v2(ds_name, standardize=True)
    k = int(len(np.unique(y)))
    t0 = time.perf_counter()
    m = NACC_G7_BootstrapFP(
        n_partitions=18, pop_size=6, n_iters=4, n_bootstrap=200, fingerprint_levels=(0.2, 0.4, 0.6, 0.8)
    ).fit(X, n_clusters=k, seed=42)
    bfp = m.get_reliability()["bootstrap_fingerprint"]
    bfp["dataset"] = ds_name
    bfp["runtime_sec"] = float(time.perf_counter() - t0)
    return bfp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "benchmark.yaml"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    nc = cfg.get("nacc", {})
    clean_seeds = [42, 43, 44, 45, 46]
    stress_seeds = [42, 43, 44]

    raw_dir = ROOT / "results_v2" / "raw"
    agg_dir = ROOT / "results_v2" / "aggregated"
    fig_dir = ROOT / "results_v2" / "figures"
    rep_dir = ROOT / "reports_v2"
    raw_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    clean_rows, stress_rows, fp_res = [], [], {}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        c_futs = [ex.submit(_eval_heldout_clean, ds, s, nc) for ds in HELDOUT_DATASETS for s in clean_seeds]
        s_futs = [ex.submit(_eval_heldout_stress, ds, s, nc) for ds in HELDOUT_ROBUSTNESS_SUBSET for s in stress_seeds]
        fp_futs = {ex.submit(_eval_heldout_g7_fp, ds): ds for ds in HELDOUT_ROBUSTNESS_SUBSET}
        for f in as_completed(c_futs):
            clean_rows.extend(f.result())
        for f in as_completed(s_futs):
            stress_rows.extend(f.result())
        for f, ds in fp_futs.items():
            fp_res[ds] = f.result()

    print(f"[Part B] Clean ({len(clean_rows)}) + Stress ({len(stress_rows)}) + G7 ({len(fp_res)}) done in {time.perf_counter()-t0:.1f}s", flush=True)
    unseen_df = _eval_unseen_stress_regimes(nc)

    clean_df = pd.DataFrame(clean_rows)
    stress_df = pd.DataFrame(stress_rows)
    clean_df.to_csv(raw_dir / "part_b_heldout_clean.csv", index=False)
    stress_df.to_csv(raw_dir / "part_b_heldout_stress.csv", index=False)
    unseen_df.to_csv(raw_dir / "part_b_unseen_stress.csv", index=False)
    (raw_dir / "part_b_heldout_g7_fp.json").write_text(json.dumps(fp_res, indent=2), encoding="utf-8")

    # Statistical tests on dataset-level means (primary unit = n_datasets) with Holm correction across ALL Part B tests
    tests_spec = [
        ("clean_heldout", clean_df, "NACC_Auto", "NACC_V6_hybrid"),
        ("clean_heldout", clean_df, "NACC_G6_Pareto", "NACC_V6_hybrid"),
        ("clean_heldout", clean_df, "NACC_G5_BatchDeconfound", "NACC_V6_hybrid"),
        ("clean_heldout", clean_df, "NACC_G4_AdaptiveOutlier", "NACC_V6_hybrid"),
        ("stress_outliers", stress_df[stress_df["perturbation"] == "outliers"], "NACC_Auto", "NACC_V6_hybrid"),
        ("stress_outliers", stress_df[stress_df["perturbation"] == "outliers"], "NACC_G4_AdaptiveOutlier", "NACC_V6_hybrid"),
        ("stress_batch", stress_df[stress_df["perturbation"] == "batch_effect"], "NACC_Auto", "NACC_V6_hybrid"),
        ("stress_batch", stress_df[stress_df["perturbation"] == "batch_effect"], "NACC_G5_BatchDeconfound", "NACC_V6_hybrid"),
    ]
    stat_rows = []
    p_ds_list = []
    p_run_list = []
    for suite_lbl, df_sub, m_a, m_b in tests_spec:
        grp_col = ["dataset"] if "perturbation" not in df_sub.columns else ["dataset"]
        ds_a = df_sub[df_sub["method"] == m_a].groupby("dataset")["ari"].mean().sort_index()
        ds_b = df_sub[df_sub["method"] == m_b].groupby("dataset")["ari"].mean().sort_index()
        p_ds = _safe_wilcoxon(ds_a.to_numpy(), ds_b.to_numpy())

        sort_cols = ["dataset", "seed"] if "level" not in df_sub.columns else ["dataset", "level", "seed"]
        ra = df_sub[df_sub["method"] == m_a].sort_values(sort_cols)["ari"].to_numpy()
        rb = df_sub[df_sub["method"] == m_b].sort_values(sort_cols)["ari"].to_numpy()
        p_run = _safe_wilcoxon(ra, rb)
        p_ds_list.append(p_ds)
        p_run_list.append(p_run)
        stat_rows.append({
            "suite": suite_lbl,
            "method": m_a,
            "reference": m_b,
            "n_datasets": len(ds_a),
            "n_runs": len(ra),
            "mean_ari_method": float(ds_a.mean()),
            "mean_ari_ref": float(ds_b.mean()),
            "delta_ari": float(np.mean(ds_a.to_numpy() - ds_b.to_numpy())),
            "p_raw_ds": p_ds,
            "p_raw_run": p_run,
        })

    ph_ds = _holm(p_ds_list)
    ph_run = _holm(p_run_list)
    for i, r in enumerate(stat_rows):
        r["p_holm_ds"] = ph_ds[i]
        r["p_holm_run"] = ph_run[i]
        r["m_tests_holm"] = len(stat_rows)
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(agg_dir / "part_b_statistical_tests.csv", index=False)

    # Trigger rates (false trigger on clean non-batch/non-sparse vs hit rate on stressed)
    auto_clean = clean_df[clean_df["method"] == "NACC_Auto"]
    auto_out = stress_df[(stress_df["method"] == "NACC_Auto") & (stress_df["perturbation"] == "outliers")]
    auto_bat = stress_df[(stress_df["method"] == "NACC_Auto") & (stress_df["perturbation"] == "batch_effect")]
    trigger_summary = {
        "clean_heldout_trigger_counts": auto_clean["auto_regime"].value_counts().to_dict(),
        "clean_heldout_any_extension_rate": float((auto_clean["auto_regime"] != "V6_default").mean()),
        "clean_heldout_g4_false_trigger_rate": float(auto_clean["auto_g4"].mean()),
        "clean_heldout_g5_false_trigger_rate": float(auto_clean["auto_g5"].mean()),
        "clean_heldout_g6_trigger_rate": float(auto_clean["auto_g6"].mean()),
        "stress_outliers_g4_hit_rate": float(auto_out["auto_g4"].mean()),
        "stress_outliers_g4_miss_rate": float(1.0 - auto_out["auto_g4"].mean()),
        "stress_batch_g5_hit_rate": float(auto_bat["auto_g5"].mean()),
        "stress_batch_g5_miss_rate": float(1.0 - auto_bat["auto_g5"].mean()),
    }
    (agg_dir / "part_b_trigger_rates.json").write_text(json.dumps(trigger_summary, indent=2), encoding="utf-8")

    # Updated improvements ledger v2
    ledger = []
    for _, r in stat_df.iterrows():
        m, st = r["method"], r["suite"]
        if st == "clean_heldout" and m == "NACC_Auto":
            verdict = "supported" if r["delta_ari"] >= -0.01 else "partially_supported"
        elif st == "stress_outliers":
            verdict = "supported" if (r["delta_ari"] > 0.05 and r["p_holm_ds"] < 0.05) else (
                "partially_supported" if r["delta_ari"] > 0.05 else "not_supported"
            )
        elif st == "stress_batch":
            verdict = "supported" if (r["delta_ari"] > 0.05 and r["p_holm_ds"] < 0.05) else (
                "partially_supported" if r["delta_ari"] > 0.05 else "not_supported"
            )
        elif st == "clean_heldout":
            verdict = "partially_supported" if r["delta_ari"] > -0.05 else "not_supported"
        else:
            verdict = "inconclusive"
        ledger.append({
            "gap_or_module": m,
            "suite": st,
            "n_datasets": int(r["n_datasets"]),
            "delta_ari": float(r["delta_ari"]),
            "p_raw_ds": float(r["p_raw_ds"]),
            "p_holm_ds": float(r["p_holm_ds"]),
            "p_holm_run": float(r["p_holm_run"]),
            "verdict": verdict,
        })
    g7_widths = [float(v["mean_overall_ci95_width"]) for v in fp_res.values()]
    g7_pairs = [len(v["significant_heterogeneous_pairs"]) for v in fp_res.values()]
    ledger.append({
        "gap_or_module": "NACC_G7_BootstrapFP",
        "suite": "heldout_6ds_bootstrap200",
        "n_datasets": len(fp_res),
        "delta_ari": 0.0,
        "p_raw_ds": np.nan,
        "p_holm_ds": np.nan,
        "p_holm_run": np.nan,
        "verdict": "supported" if any(c > 0 for c in g7_pairs) else "partially_supported",
    })
    pd.DataFrame(ledger).to_csv(rep_dir / "improvements_ledger_v2.csv", index=False)

    # Plot comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    c_means = clean_df.groupby("method")["ari"].mean().sort_values()
    axes[0].barh(c_means.index, c_means.values, color="#2b6cb0")
    axes[0].set_title("Held-Out Clean Mean ARI (n=15 datasets)")
    axes[0].set_xlabel("Mean ARI")
    axes[0].grid(axis="x", alpha=0.3)

    out_sub = stress_df[stress_df["perturbation"] == "outliers"].groupby("method")["ari"].mean().sort_values()
    axes[1].barh(out_sub.index, out_sub.values, color="#c53030")
    axes[1].set_title("Held-Out Outliers Stress Mean ARI (n=6 datasets)")
    axes[1].set_xlabel("Mean ARI")
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_b1_nacc_auto_comparison.png")
    plt.close(fig)
    print(f"[Part B] Complete in {time.perf_counter()-t0:.1f}s -> reports_v2/improvements_ledger_v2.csv", flush=True)


if __name__ == "__main__":
    main()
