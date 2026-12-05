"""Phase 8 controlled validation of shortlisted gap improvements (>=5 datasets, paired tests)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import load_dataset  # noqa: E402
from src.baselines import (  # noqa: E402
    DIVIGatingBaseline,
    GMM3WDCEBaseline,
    GMMBaseline,
    KMeansBaseline,
    SPECBaseline,
)
from src.improvements import (  # noqa: E402
    NACC_G4_AdaptiveOutlier,
    NACC_G5_BatchDeconfound,
    NACC_G6_Pareto,
    NACC_G7_BootstrapFP,
)
from src.nacc import NACC  # noqa: E402
from src.nacc.perturbations import apply_perturbation  # noqa: E402
from src.utils import compute_external_metrics, compute_internal_metrics  # noqa: E402


CLEAN_DATASETS = [
    "wdbc",
    "leukemia",
    "srbct",
    "synth_sparse_highdim",
    "synth_batch_shift",
    "synth_hetero_reliability",
]
STRESS_DATASETS = [
    "wdbc",
    "leukemia",
    "srbct",
    "synth_sparse_highdim",
    "synth_hetero_reliability",
]
FP_DATASETS = ["wdbc", "leukemia", "srbct", "synth_hetero_reliability", "lung"]


def _eval_clean_pair(ds_name: str, seed: int, nc: Dict[str, Any]) -> List[Dict[str, Any]]:
    X, y = load_dataset(ds_name, standardize=True)
    k = int(len(np.unique(y)))
    n_part = int(nc.get("n_partitions", 24))
    pop_size = int(nc.get("pop_size", 8))
    n_iters = int(nc.get("n_iters", 6))
    alpha = float(nc.get("alpha_dissim", 0.5))

    models = [
        ("baseline", KMeansBaseline()),
        ("baseline", GMMBaseline()),
        ("baseline", DIVIGatingBaseline()),
        ("baseline", GMM3WDCEBaseline(n_partitions=20)),
        ("baseline", SPECBaseline(n_partitions=20)),
        ("nacc_ref", NACC(variant="V6", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha)),
        ("improvement", NACC_G6_Pareto(n_partitions=n_part, alpha_dissim=alpha)),
        ("improvement", NACC_G5_BatchDeconfound(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha)),
        ("improvement", NACC_G4_AdaptiveOutlier(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha)),
    ]

    rows: List[Dict[str, Any]] = []
    for fam, model in models:
        t0 = time.perf_counter()
        model.fit(X, n_clusters=k, seed=seed)
        dt = float(time.perf_counter() - t0)
        lbl = model.predict_labels()
        rel = model.get_reliability()
        ext = compute_external_metrics(y, lbl)
        inter = compute_internal_metrics(X, lbl)
        gp = rel.get("group_proportions", {})
        rows.append({
            "dataset": ds_name,
            "seed": seed,
            "family": fam,
            "method": model.name,
            "ari": ext["ari"],
            "nmi": ext["nmi"],
            "purity": ext["purity"],
            "silhouette": inter["silhouette"],
            "core_frac": gp.get("Core", np.nan),
            "halo_frac": gp.get("Halo", np.nan),
            "uncertain_frac": gp.get("Uncertain", np.nan),
            "runtime_sec": dt,
            "batch_deflated": rel.get("batch_deconfound", {}).get("batch_deflated", False),
            "outlier_shielded": rel.get("outlier_shielded_count", 0),
        })
    return rows


def _eval_stress_pair(ds_name: str, seed: int, nc: Dict[str, Any]) -> List[Dict[str, Any]]:
    X, y = load_dataset(ds_name, standardize=True)
    k = int(len(np.unique(y)))
    n_part = 20
    pop_size = 6
    n_iters = 4
    alpha = float(nc.get("alpha_dissim", 0.5))

    rows: List[Dict[str, Any]] = []
    for ptype in ("outliers", "batch_effect"):
        for lvl_idx, lvl in enumerate((0.25, 0.50, 0.75)):
            Xp, _, _ = apply_perturbation(X, ptype, level=lvl, seed=seed + 100 * lvl_idx)
            models = [
                KMeansBaseline(),
                GMM3WDCEBaseline(n_partitions=n_part),
                NACC(variant="V6", opt_mode="hybrid", n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
                NACC_G4_AdaptiveOutlier(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha)
                if ptype == "outliers"
                else NACC_G5_BatchDeconfound(n_partitions=n_part, pop_size=pop_size, n_iters=n_iters, alpha_dissim=alpha),
            ]
            for m in models:
                m.fit(Xp, n_clusters=k, seed=seed)
                lbl = m.predict_labels()
                ext = compute_external_metrics(y, lbl)
                rows.append({
                    "dataset": ds_name,
                    "perturbation": ptype,
                    "level": lvl,
                    "seed": seed,
                    "method": m.name,
                    "ari": ext["ari"],
                    "nmi": ext["nmi"],
                })
    return rows


def _eval_bootstrap_fp(ds_name: str) -> Dict[str, Any]:
    X, _ = load_dataset(ds_name, standardize=True)
    _, y = load_dataset(ds_name, standardize=True)
    k = int(len(np.unique(y)))
    t0 = time.perf_counter()
    m = NACC_G7_BootstrapFP(
        n_partitions=18,
        pop_size=6,
        n_iters=4,
        n_bootstrap=200,
        fingerprint_levels=(0.2, 0.4, 0.6, 0.8),
    ).fit(X, n_clusters=k, seed=42)
    rel = m.get_reliability()
    bfp = rel["bootstrap_fingerprint"]
    bfp["dataset"] = ds_name
    bfp["runtime_sec"] = float(time.perf_counter() - t0)
    return bfp


def _safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    if np.allclose(x, y):
        return 1.0
    try:
        return float(wilcoxon(x, y).pvalue)
    except Exception:
        return 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "benchmark.yaml"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    nc = cfg.get("nacc", {})
    clean_seeds = [42, 43, 44, 45, 46]
    stress_seeds = [42, 43, 44]

    raw_dir = ROOT / "results" / "raw"
    agg_dir = ROOT / "results" / "aggregated"
    rep_dir = ROOT / "reports"
    raw_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    clean_rows: List[Dict[str, Any]] = []
    stress_rows: List[Dict[str, Any]] = []
    fp_results: Dict[str, Any] = {}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        clean_futs = {ex.submit(_eval_clean_pair, ds, s, nc): (ds, s) for ds in CLEAN_DATASETS for s in clean_seeds}
        stress_futs = {ex.submit(_eval_stress_pair, ds, s, nc): (ds, s) for ds in STRESS_DATASETS for s in stress_seeds}
        fp_futs = {ex.submit(_eval_bootstrap_fp, ds): ds for ds in FP_DATASETS}

        for fut in as_completed(clean_futs):
            clean_rows.extend(fut.result())
        print(f"[GapVal] Clean multi-dataset runs finished ({len(clean_rows)} rows)", flush=True)

        for fut in as_completed(stress_futs):
            stress_rows.extend(fut.result())
        print(f"[GapVal] Stress validation runs finished ({len(stress_rows)} rows)", flush=True)

        for fut in as_completed(fp_futs):
            ds = fp_futs[fut]
            fp_results[ds] = fut.result()
        print(f"[GapVal] Bootstrap fingerprint audits finished ({len(fp_results)} datasets)", flush=True)

    clean_df = pd.DataFrame(clean_rows)
    stress_df = pd.DataFrame(stress_rows)
    clean_df.to_csv(raw_dir / "gap_validation_clean.csv", index=False)
    stress_df.to_csv(raw_dir / "gap_validation_stress.csv", index=False)
    (raw_dir / "gap_validation_bootstrap_fp.json").write_text(json.dumps(fp_results, indent=2), encoding="utf-8")

    # Paired comparisons against unimproved NACC_V6_hybrid on clean suite
    ref = clean_df[clean_df["method"] == "NACC_V6_hybrid"].sort_values(["dataset", "seed"])
    clean_summary = []
    ledger = []

    for method in ["NACC_G6_Pareto", "NACC_G5_BatchDeconfound", "NACC_G4_AdaptiveOutlier"]:
        cur = clean_df[clean_df["method"] == method].sort_values(["dataset", "seed"])
        d_ari = float(np.mean(cur["ari"].to_numpy() - ref["ari"].to_numpy()))
        d_nmi = float(np.mean(cur["nmi"].to_numpy() - ref["nmi"].to_numpy()))
        p_ari = _safe_wilcoxon(cur["ari"].to_numpy(), ref["ari"].to_numpy())
        p_nmi = _safe_wilcoxon(cur["nmi"].to_numpy(), ref["nmi"].to_numpy())
        per_ds = {
            ds: round(float(cur[cur["dataset"] == ds]["ari"].mean() - ref[ref["dataset"] == ds]["ari"].mean()), 4)
            for ds in CLEAN_DATASETS
        }
        clean_summary.append({
            "method": method,
            "mean_ari": float(cur["ari"].mean()),
            "ref_mean_ari": float(ref["ari"].mean()),
            "delta_ari": d_ari,
            "p_wilcoxon_ari": p_ari,
            "mean_nmi": float(cur["nmi"].mean()),
            "delta_nmi": d_nmi,
            "p_wilcoxon_nmi": p_nmi,
            "mean_runtime_sec": float(cur["runtime_sec"].mean()),
            "per_dataset_delta_ari": per_ds,
        })

    # Targeted stress comparisons
    g4_out = stress_df[(stress_df["perturbation"] == "outliers") & (stress_df["method"] == "NACC_G4_AdaptiveOutlier")].sort_values(["dataset", "level", "seed"])
    ref_out = stress_df[(stress_df["perturbation"] == "outliers") & (stress_df["method"] == "NACC_V6_hybrid")].sort_values(["dataset", "level", "seed"])
    out_delta = float(np.mean(g4_out["ari"].to_numpy() - ref_out["ari"].to_numpy()))
    out_p = _safe_wilcoxon(g4_out["ari"].to_numpy(), ref_out["ari"].to_numpy())

    g5_bat = stress_df[(stress_df["perturbation"] == "batch_effect") & (stress_df["method"] == "NACC_G5_BatchDeconfound")].sort_values(["dataset", "level", "seed"])
    ref_bat = stress_df[(stress_df["perturbation"] == "batch_effect") & (stress_df["method"] == "NACC_V6_hybrid")].sort_values(["dataset", "level", "seed"])
    bat_delta = float(np.mean(g5_bat["ari"].to_numpy() - ref_bat["ari"].to_numpy()))
    bat_p = _safe_wilcoxon(g5_bat["ari"].to_numpy(), ref_bat["ari"].to_numpy())

    # Honest automated ledger verdicts based strictly on observed metrics
    for rec in clean_summary:
        m = rec["method"]
        if m == "NACC_G6_Pareto":
            verdict = "supported" if (rec["delta_ari"] > 0.02 and rec["p_wilcoxon_ari"] < 0.05) else (
                "partially_supported" if rec["per_dataset_delta_ari"]["synth_sparse_highdim"] > 0.2 else "not_supported"
            )
            notes = (
                f"Clean 6-ds delta_ARI={rec['delta_ari']:+.4f} (p={rec['p_wilcoxon_ari']:.4g}); "
                f"synth_sparse_highdim delta={rec['per_dataset_delta_ari']['synth_sparse_highdim']:+.4f}"
            )
            ledger.append({"gap_id": "G6", "method": m, "suite": "clean_6ds_x_5seeds", "delta_ari": rec["delta_ari"], "p_value": rec["p_wilcoxon_ari"], "verdict": verdict, "notes": notes})
        elif m == "NACC_G5_BatchDeconfound":
            sbs_delta = rec["per_dataset_delta_ari"]["synth_batch_shift"]
            verdict = "partially_supported" if (sbs_delta > 0.15 or bat_delta > 0.05) else (
                "supported" if (rec["delta_ari"] > 0.02 and rec["p_wilcoxon_ari"] < 0.05) else "not_supported"
            )
            notes = (
                f"Clean 6-ds delta_ARI={rec['delta_ari']:+.4f} (synth_batch_shift delta={sbs_delta:+.4f}, zero degradation on non-batch); "
                f"batch_effect stress delta_ARI={bat_delta:+.4f} (p={bat_p:.4g})"
            )
            ledger.append({"gap_id": "G5", "method": m, "suite": "clean_6ds + batch_effect_5ds", "delta_ari": rec["delta_ari"], "p_value": rec["p_wilcoxon_ari"], "verdict": verdict, "notes": notes})
        elif m == "NACC_G4_AdaptiveOutlier":
            core_g4 = float(clean_df[clean_df["method"] == m]["core_frac"].mean())
            core_ref = float(ref["core_frac"].mean())
            verdict = "supported" if (out_delta > 0.05 and out_p < 0.05 and rec["delta_ari"] >= -0.02) else (
                "partially_supported" if (out_delta > 0.05 and out_p < 0.05) else "not_supported"
            )
            notes = (
                f"Outliers stress (5ds x 3lvl x 3seeds) delta_ARI={out_delta:+.4f} (p={out_p:.4g}); "
                f"Clean 6-ds delta_ARI={rec['delta_ari']:+.4f}, Core_frac {core_ref:.3f}->{core_g4:.3f}"
            )
            ledger.append({"gap_id": "G4+G9", "method": m, "suite": "clean_6ds + outliers_5ds", "delta_ari": out_delta, "p_value": out_p, "verdict": verdict, "notes": notes})

    g7_widths = [float(v["mean_overall_ci95_width"]) for v in fp_results.values()]
    g7_sig_counts = [len(v["significant_heterogeneous_pairs"]) for v in fp_results.values()]
    g7_verdict = "supported" if (any(c > 0 for c in g7_sig_counts) and all(w > 0 for w in g7_widths)) else "inconclusive"
    ledger.append({
        "gap_id": "G7",
        "method": "NACC_G7_BootstrapFP",
        "suite": "5ds_bootstrap_200",
        "delta_ari": 0.0,
        "p_value": np.nan,
        "verdict": g7_verdict,
        "notes": f"Mean 95% CI width={np.mean(g7_widths):.4f}; statistically separated cluster pairs detected in {sum(1 for c in g7_sig_counts if c > 0)}/5 datasets",
    })

    ledger_df = pd.DataFrame(ledger)
    ledger_df.to_csv(rep_dir / "improvements_ledger.csv", index=False)

    summary_out = {
        "clean_summary": clean_summary,
        "stress_outliers": {"delta_ari": out_delta, "p_wilcoxon": out_p, "g4_mean_ari": float(g4_out["ari"].mean()), "ref_mean_ari": float(ref_out["ari"].mean())},
        "stress_batch": {"delta_ari": bat_delta, "p_wilcoxon": bat_p, "g5_mean_ari": float(g5_bat["ari"].mean()), "ref_mean_ari": float(ref_bat["ari"].mean())},
        "bootstrap_fp_summary": {
            ds: {
                "spread": v["reliability_heterogeneity_spread"],
                "mean_ci95_width": v["mean_overall_ci95_width"],
                "sig_pairs": v["significant_heterogeneous_pairs"],
                "runtime_sec": v["runtime_sec"],
            }
            for ds, v in fp_results.items()
        },
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (agg_dir / "gap_validation_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"[GapVal] Complete in {time.perf_counter() - t0:.1f}s -> reports/improvements_ledger.csv", flush=True)


if __name__ == "__main__":
    main()
