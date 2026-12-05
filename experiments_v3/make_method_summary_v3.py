"""Build Phase 6 summary, presentation, and audit tables in results_v3/tables/.

Reads saved Phase 6 held-out run outputs (results_v3/raw/heldout_oracle_runs.csv and
results_v3/raw/heldout_estk_runs.csv) plus results_v3/aggregated/heldout_statistics.json.
Because per-sample cluster label vectors were not saved to CSV in Phase 6, recomputes
labels deterministically from the SHA-256 frozen code with the exact same datasets,
preprocessing, and seeds (42..51) to compute exact pairwise seed-to-seed ARI stability
under the intent-to-cluster (ITC) convention, caching the recomputed stability table to
results_v3/tables/_pairwise_stability_v3.csv.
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
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v3.loader_v3 import HELDOUT_V3_DATASETS, load_dataset_v3  # noqa: E402
from src.newalgo.baselines_v3 import V3_BASELINE_NAMES, build_v3_baselines  # noqa: E402
from src.newalgo.specdual_ec import V3_NEWALGO_NAMES, build_v3_newalgo_suite  # noqa: E402


ALL_METHODS: List[str] = V3_BASELINE_NAMES + V3_NEWALGO_NAMES
SEEDS: List[int] = list(range(42, 52))
TABLES_DIR = ROOT / "results_v3" / "tables"
SUMMARY_COLS: List[str] = [
    "k_regime",
    "method_id",
    "completion_rate",
    "ari_itc_mean",
    "nmi_itc_mean",
    "stab_ari_pairwise_itc",
    "silhouette_input_mean",
    "runtime_sec_median",
    "peak_memory_mb_median",
]


def _instantiate_method(method_id: str) -> Any:
    suite = build_v3_newalgo_suite()
    if method_id in suite:
        return suite[method_id]
    bases = build_v3_baselines()
    if method_id in bases:
        return bases[method_id]
    raise KeyError(f"Unknown method_id: {method_id}")


def _is_completed_row(row: pd.Series) -> bool:
    """ITC completion rule: valid finite non-single-all-noise clustering."""
    if pd.isna(row["k_found"]) or int(row["k_found"]) < 1:
        return False
    if pd.isna(row["ari"]) or pd.isna(row["nmi"]):
        return False
    if str(row["method"]) == "hdbscan" and float(row["noise_frac"]) >= 1.0 - 1e-9:
        return False
    return True


def _recompute_method_dataset_stability(ds_name: str, k_regime: str, method_id: str) -> Dict[str, Any]:
    """Recompute 10-seed label vectors for (k_regime, dataset, method) and compute 45-pair ITC ARI."""
    X, y = load_dataset_v3(ds_name, standardize=True)
    k_true = int(len(np.unique(y)))
    n_arg = k_true if k_regime == "fixed_k" else None

    # Agglomerative and HDBSCAN take no RNG seed in sklearn/baselines_v3; verify seeds 42 & 43 match.
    unseeded_algos = {"agglomerative", "hdbscan"}
    label_by_seed: Dict[int, np.ndarray] = {}
    comp_by_seed: Dict[int, bool] = {}

    if method_id in unseeded_algos:
        m42 = _instantiate_method(method_id).fit(X, n_clusters=n_arg, seed=42)
        m43 = _instantiate_method(method_id).fit(X, n_clusters=n_arg, seed=43)
        l42 = m42.predict_labels()
        l43 = m43.predict_labels()
        assert np.array_equal(l42, l43), f"{method_id} differed between seed 42 and 43 on {ds_name}"
        nf = float(m42.get_reliability().get("noise_frac", 0.0))
        ok = not (method_id == "hdbscan" and nf >= 1.0 - 1e-9)
        for sd in SEEDS:
            label_by_seed[sd] = l42
            comp_by_seed[sd] = ok
    else:
        for sd in SEEDS:
            m = _instantiate_method(method_id).fit(X, n_clusters=n_arg, seed=sd)
            lbl = m.predict_labels()
            nf = float(m.get_reliability().get("noise_frac", 0.0))
            ok = not (method_id == "hdbscan" and nf >= 1.0 - 1e-9)
            label_by_seed[sd] = lbl
            comp_by_seed[sd] = ok

    pair_aris: List[float] = []
    for i in range(len(SEEDS)):
        for j in range(i + 1, len(SEEDS)):
            si, sj = SEEDS[i], SEEDS[j]
            if comp_by_seed[si] and comp_by_seed[sj]:
                pair_aris.append(float(adjusted_rand_score(label_by_seed[si], label_by_seed[sj])))
            else:
                pair_aris.append(0.0)

    return {
        "k_regime": k_regime,
        "dataset": ds_name,
        "method_id": method_id,
        "stab_ari_pairwise_itc": float(np.mean(pair_aris)),
        "recomputed_ari_mean": float(np.mean([adjusted_rand_score(y, label_by_seed[sd]) if comp_by_seed[sd] else 0.0 for sd in SEEDS])),
    }


def _compute_or_load_stability(workers: int, recompute: bool) -> pd.DataFrame:
    cache_path = TABLES_DIR / "_pairwise_stability_v3.csv"
    if cache_path.exists() and not recompute:
        df = pd.read_csv(cache_path)
        if len(df) == len(HELDOUT_V3_DATASETS) * len(ALL_METHODS) * 2:
            print(f"[make_method_summary_v3] Loaded cached stability ({len(df)} rows) from {cache_path}")
            return df

    t0 = time.perf_counter()
    tasks = [
        (ds, reg, mid)
        for reg in ("fixed_k", "unknown_k")
        for ds in HELDOUT_V3_DATASETS
        for mid in ALL_METHODS
    ]
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_recompute_method_dataset_stability, ds, reg, mid) for ds, reg, mid in tasks]
        for idx, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if idx % 50 == 0 or idx == len(futs):
                print(f"[make_method_summary_v3] Stability tasks: {idx}/{len(futs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows).sort_values(["k_regime", "method_id", "dataset"]).reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def _fmt_md_tex(val: Any, dec: int = 4, bold: bool = False, dash_if_na: bool = True, tex: bool = False) -> str:
    if pd.isna(val) or val == "":
        return "--" if (dash_if_na and tex) else ("-" if dash_if_na else "")
    s = f"{float(val):.{dec}f}"
    if bold:
        return f"\\textbf{{{s}}}" if tex else f"**{s}**"
    return s


def _build_presentation_tables(sum_df: pd.DataFrame) -> None:
    lines_md = [
        "# Phase 6 Held-Out Method Summary (`results_v3/tables/method_summary_v3.md`)",
        "",
        "**Caption:** Prospective comparison across `19` brand-new held-out biomedical/molecular and synthetic cohorts (`10` seeds `42..51` per dataset; `190` planned runs per method per K-regime). Under the intent-to-cluster (ITC) convention, uncompleted runs (including HDBSCAN all-noise outputs where `noise_frac = 1.0`, `130/190` runs across 13 datasets) receive `ARI = 0`, `NMI = 0`, and pairwise seed-stability `ARI = 0`. `ari_itc_mean`, `nmi_itc_mean`, `stab_ari_pairwise_itc`, and `silhouette_input_mean` are computed as per-dataset means first, then averaged across datasets so every dataset carries equal weight (`n = 19` primary unit). `runtime_sec_median` and `peak_memory_mb_median` report medians across completed runs (`peak_mem_mb` measured via `tracemalloc` at seed 42). Within each block, rows are sorted by `ari_itc_mean` (highest first); best values per column are **bolded** (lowest for runtime and memory); incomplete methods (`completion_rate < 1.0`) are tagged `(incomp.)`.",
        "",
    ]

    lines_tex = [
        "% Auto-generated by experiments_v3/make_method_summary_v3.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Prospective held-out benchmark across 19 brand-new datasets (10 seeds each; 190 planned runs per method per regime). Primary inference averages metrics within each dataset first, then across datasets ($n=19$). Under the intent-to-cluster (ITC) convention, uncompleted runs (including all-noise HDBSCAN runs with $\\mathrm{noise\\_frac}=1.0$) count as $\\mathrm{ARI}=0$, $\\mathrm{NMI}=0$, and pairwise stability $0$. Silhouette, median runtime, and median peak memory (seed 42 \\texttt{tracemalloc}) are aggregated over completed runs. Best per column is bolded (lowest for runtime/memory).}",
        "\\label{tab:heldout_method_summary_v3}",
        "\\begin{tabular}{lccccccc}",
        "\\hline",
        "Method & Comp. & ARI (ITC) & NMI (ITC) & Pair. Stab. & Sil. (Input) & Time (s, med) & Mem (MB, med) \\\\",
        "\\hline",
    ]

    for reg, reg_title in [("fixed_k", "Fixed-K (Oracle K Given)"), ("unknown_k", "Unknown-K (Label-Free Estimated K)")]:
        sub = sum_df[sum_df["k_regime"] == reg].sort_values("ari_itc_mean", ascending=False).copy()
        best_comp = float(sub["completion_rate"].max())
        best_ari = float(sub["ari_itc_mean"].max())
        best_nmi = float(sub["nmi_itc_mean"].max())
        best_stab = float(sub["stab_ari_pairwise_itc"].max())
        best_sil = float(sub["silhouette_input_mean"].max())
        best_rt = float(sub["runtime_sec_median"].min())
        best_mem = float(sub["peak_memory_mb_median"].min())

        lines_md.extend([
            f"## {reg_title}",
            "",
            "| Method | Completion | ARI (ITC) | NMI (ITC) | Pairwise Stab. (ITC) | Silhouette (Input) | Runtime (s, med) | Peak Mem (MB, med) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        lines_tex.append(f"\\multicolumn{{8}}{{l}}{{\\textbf{{{reg_title}}}}} \\\\")
        lines_tex.append("\\hline")

        for _, r in sub.iterrows():
            mid = str(r["method_id"])
            comp = float(r["completion_rate"])
            tag = " (incomp.)" if comp < 1.0 else ""
            name_md = f"`{mid}`{tag}"
            mid_esc = mid.replace("_", "\\_")
            name_tex = f"\\texttt{{{mid_esc}}}{tag}"

            tol = 1e-12
            md_cells = [
                name_md,
                _fmt_md_tex(comp, 4, abs(comp - best_comp) <= tol, tex=False),
                _fmt_md_tex(r["ari_itc_mean"], 4, abs(r["ari_itc_mean"] - best_ari) <= tol, tex=False),
                _fmt_md_tex(r["nmi_itc_mean"], 4, abs(r["nmi_itc_mean"] - best_nmi) <= tol, tex=False),
                _fmt_md_tex(r["stab_ari_pairwise_itc"], 4, abs(r["stab_ari_pairwise_itc"] - best_stab) <= tol, tex=False),
                _fmt_md_tex(r["silhouette_input_mean"], 4, abs(r["silhouette_input_mean"] - best_sil) <= tol, tex=False),
                _fmt_md_tex(r["runtime_sec_median"], 2, abs(r["runtime_sec_median"] - best_rt) <= tol, tex=False),
                _fmt_md_tex(r["peak_memory_mb_median"], 2, abs(r["peak_memory_mb_median"] - best_mem) <= tol, tex=False),
            ]
            lines_md.append("| " + " | ".join(md_cells) + " |")

            tex_cells = [
                name_tex,
                _fmt_md_tex(comp, 4, abs(comp - best_comp) <= tol, tex=True),
                _fmt_md_tex(r["ari_itc_mean"], 4, abs(r["ari_itc_mean"] - best_ari) <= tol, tex=True),
                _fmt_md_tex(r["nmi_itc_mean"], 4, abs(r["nmi_itc_mean"] - best_nmi) <= tol, tex=True),
                _fmt_md_tex(r["stab_ari_pairwise_itc"], 4, abs(r["stab_ari_pairwise_itc"] - best_stab) <= tol, tex=True),
                _fmt_md_tex(r["silhouette_input_mean"], 4, abs(r["silhouette_input_mean"] - best_sil) <= tol, tex=True),
                _fmt_md_tex(r["runtime_sec_median"], 2, abs(r["runtime_sec_median"] - best_rt) <= tol, tex=True),
                _fmt_md_tex(r["peak_memory_mb_median"], 2, abs(r["peak_memory_mb_median"] - best_mem) <= tol, tex=True),
            ]
            lines_tex.append(" & ".join(tex_cells) + " \\\\")

        lines_md.append("")
        lines_tex.append("\\hline")

    lines_tex.extend([
        "\\end{tabular}",
        "\\end{table*}",
    ])
    (TABLES_DIR / "method_summary_v3.md").write_text("\n".join(lines_md) + "\n", encoding="utf-8")
    (TABLES_DIR / "method_summary_v3.tex").write_text("\n".join(lines_tex) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--recompute-stability", action="store_true")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    stab_df = _compute_or_load_stability(workers=args.workers, recompute=args.recompute_stability)

    raw_oracle = pd.read_csv(ROOT / "results_v3" / "raw" / "heldout_oracle_runs.csv")
    raw_estk = pd.read_csv(ROOT / "results_v3" / "raw" / "heldout_estk_runs.csv")
    raw_oracle["k_regime"] = "fixed_k"
    raw_estk["k_regime"] = "unknown_k"
    raw_all = pd.concat([raw_oracle, raw_estk], ignore_index=True)
    raw_all["completed"] = raw_all.apply(_is_completed_row, axis=1)
    raw_all["ari_itc"] = np.where(raw_all["completed"], raw_all["ari"].astype(float), 0.0)
    raw_all["nmi_itc"] = np.where(raw_all["completed"], raw_all["nmi"].astype(float), 0.0)

    # Audit: check recomputed ARI vs saved ARI for all completed runs
    saved_ds_ari = raw_all.groupby(["k_regime", "dataset", "method"], as_index=False)["ari_itc"].mean().rename(columns={"method": "method_id"})
    audit_m = pd.merge(stab_df, saved_ds_ari, on=["k_regime", "dataset", "method_id"])
    max_ari_drift = float((audit_m["recomputed_ari_mean"] - audit_m["ari_itc"]).abs().max())
    print(f"[make_method_summary_v3] Max |recomputed_ARI - saved_ARI| across 494 (regime,ds,method) cells: {max_ari_drift:.8f}")

    # Build method_by_dataset_v3.csv (all 2 x 13 x 19 = 494 cells)
    by_ds_rows: List[Dict[str, Any]] = []
    stab_map = stab_df.set_index(["k_regime", "dataset", "method_id"])["stab_ari_pairwise_itc"].to_dict()

    for reg in ("fixed_k", "unknown_k"):
        for mid in ALL_METHODS:
            for ds in HELDOUT_V3_DATASETS:
                sub = raw_all[(raw_all["k_regime"] == reg) & (raw_all["method"] == mid) & (raw_all["dataset"] == ds)]
                comp_mask = sub["completed"].values
                comp_rate = float(np.mean(comp_mask)) if len(sub) > 0 else 0.0
                ari_itc = float(sub["ari_itc"].mean()) if len(sub) > 0 else 0.0
                nmi_itc = float(sub["nmi_itc"].mean()) if len(sub) > 0 else 0.0
                stab_val = float(stab_map[(reg, ds, mid)])

                # Silhouette over completed multi-cluster runs (blank if 0 completed or single cluster only)
                comp_sil_sub = sub[sub["completed"] & (sub["k_found"] >= 2)]
                sil_val = float(comp_sil_sub["silhouette"].mean()) if len(comp_sil_sub) > 0 else np.nan

                comp_sub = sub[sub["completed"]]
                rt_med = float(comp_sub["runtime_sec"].median()) if len(comp_sub) > 0 else np.nan
                mem_sub = comp_sub["peak_mem_mb"].dropna()
                mem_med = float(mem_sub.median()) if len(mem_sub) > 0 else np.nan

                by_ds_rows.append({
                    "k_regime": reg,
                    "method_id": mid,
                    "dataset": ds,
                    "completion_rate": round(comp_rate, 4),
                    "ari_itc_mean": round(ari_itc, 4),
                    "nmi_itc_mean": round(nmi_itc, 4),
                    "stab_ari_pairwise_itc": round(stab_val, 4),
                    "silhouette_input_mean": round(sil_val, 4) if pd.notna(sil_val) else np.nan,
                    "runtime_sec_median": round(rt_med, 2) if pd.notna(rt_med) else np.nan,
                    "peak_memory_mb_median": round(mem_med, 2) if pd.notna(mem_med) else np.nan,
                    # Unrounded auxiliaries for exact summary aggregation
                    "_ari_raw": ari_itc,
                    "_nmi_raw": nmi_itc,
                    "_stab_raw": stab_val,
                    "_sil_raw": sil_val,
                })

    by_ds_df = pd.DataFrame(by_ds_rows)
    by_ds_out = by_ds_df.drop(columns=["_ari_raw", "_nmi_raw", "_stab_raw", "_sil_raw"])
    by_ds_out.to_csv(TABLES_DIR / "method_by_dataset_v3.csv", index=False)

    # Build method_summary_v3.csv (26 rows: 2 regimes x 13 methods)
    sum_rows: List[Dict[str, Any]] = []
    for reg in ("fixed_k", "unknown_k"):
        for mid in ALL_METHODS:
            sub_ds = by_ds_df[(by_ds_df["k_regime"] == reg) & (by_ds_df["method_id"] == mid)]
            sub_raw = raw_all[(raw_all["k_regime"] == reg) & (raw_all["method"] == mid)]

            comp_rate = float(sub_raw["completed"].mean())
            ari_mean = float(sub_ds["_ari_raw"].mean())
            nmi_mean = float(sub_ds["_nmi_raw"].mean())
            stab_mean = float(sub_ds["_stab_raw"].mean())

            sil_valid = sub_ds["_sil_raw"].dropna()
            sil_mean = float(sil_valid.mean()) if len(sil_valid) > 0 else np.nan

            comp_runs = sub_raw[sub_raw["completed"]]
            rt_med = float(comp_runs["runtime_sec"].median()) if len(comp_runs) > 0 else np.nan
            mem_runs = comp_runs["peak_mem_mb"].dropna()
            mem_med = float(mem_runs.median()) if len(mem_runs) > 0 else np.nan

            sum_rows.append({
                "k_regime": reg,
                "method_id": mid,
                "completion_rate": round(comp_rate, 4),
                "ari_itc_mean": round(ari_mean, 4),
                "nmi_itc_mean": round(nmi_mean, 4),
                "stab_ari_pairwise_itc": round(stab_mean, 4),
                "silhouette_input_mean": round(sil_mean, 4) if pd.notna(sil_mean) else np.nan,
                "runtime_sec_median": round(rt_med, 2) if pd.notna(rt_med) else np.nan,
                "peak_memory_mb_median": round(mem_med, 2) if pd.notna(mem_med) else np.nan,
            })

    sum_df = pd.DataFrame(sum_rows)[SUMMARY_COLS]
    sum_df.to_csv(TABLES_DIR / "method_summary_v3.csv", index=False)
    _build_presentation_tables(sum_df)

    # Build method_ranks_v3.csv (rank per dataset by ari_itc, W/T/L vs specdual_ec)
    rank_rows: List[Dict[str, Any]] = []
    for reg in ("fixed_k", "unknown_k"):
        sub_ds = by_ds_df[by_ds_df["k_regime"] == reg]
        piv = sub_ds.pivot(index="dataset", columns="method_id", values="_ari_raw")[ALL_METHODS]
        ranks = piv.rank(axis=1, ascending=False)
        spec_vals = piv["specdual_ec"]
        for mid in ALL_METHODS:
            vals = piv[mid]
            diff = vals - spec_vals  # positive => method_id beat specdual_ec
            w = int((diff > 1e-4).sum())
            t = int((diff.abs() <= 1e-4).sum())
            l = int((diff < -1e-4).sum())
            rank_rows.append({
                "k_regime": reg,
                "method_id": mid,
                "ari_itc_mean": round(float(vals.mean()), 4),
                "mean_rank": round(float(ranks[mid].mean()), 4),
                "wins_vs_specdual_ec": w if mid != "specdual_ec" else 0,
                "ties_vs_specdual_ec": t if mid != "specdual_ec" else 19,
                "losses_vs_specdual_ec": l if mid != "specdual_ec" else 0,
                "specdual_ec_wins": l if mid != "specdual_ec" else 0,
                "specdual_ec_losses": w if mid != "specdual_ec" else 0,
            })
    pd.DataFrame(rank_rows).sort_values(["k_regime", "mean_rank"]).to_csv(TABLES_DIR / "method_ranks_v3.csv", index=False)

    # Build method_stats_v3.csv directly from heldout_statistics.json (strictly per-dataset n=19)
    with open(ROOT / "results_v3" / "aggregated" / "heldout_statistics.json", encoding="utf-8") as f:
        stats = json.load(f)

    stat_rows: List[Dict[str, Any]] = []
    for reg, skey in [("fixed_k", "heldout_oracle"), ("unknown_k", "heldout_estk")]:
        st = stats[skey]
        stat_rows.append({
            "k_regime": reg,
            "test_type": "friedman_omnibus",
            "comparator": "all_13_methods",
            "unit_of_analysis": f"n = {st['n_datasets']} datasets (per-dataset means)",
            "n_comparisons": 1,
            "statistic": round(float(st["friedman_chi2"]), 4),
            "p_raw": float(st["friedman_p"]),
            "p_holm_9_baselines": np.nan,
            "p_holm_12_all": np.nan,
            "p_holm_24_family": np.nan,
            "mean_diff_specdual_minus_comp": np.nan,
            "ci95_lo": np.nan,
            "ci95_hi": np.nan,
            "cohens_dz": np.nan,
            "cliffs_d": np.nan,
            "nemenyi_cd_alpha05": round(float(st["nemenyi_cd_alpha05"]), 4),
            "verdict": "significant_omnibus" if st["friedman_p"] < 0.05 else "non_significant",
        })
        for c in st["comparisons"]:
            is_base = bool(c["is_baseline"])
            stat_rows.append({
                "k_regime": reg,
                "test_type": "wilcoxon_signed_rank_vs_specdual_ec",
                "comparator": c["comparator"],
                "unit_of_analysis": f"n = {st['n_datasets']} datasets (per-dataset means)",
                "n_comparisons": 9 if is_base else 12,
                "statistic": np.nan,
                "p_raw": round(float(c["p_raw"]), 6),
                "p_holm_9_baselines": round(float(c["p_holm_9"]), 6) if pd.notna(c["p_holm_9"]) else np.nan,
                "p_holm_12_all": round(float(c["p_holm_12"]), 6),
                "p_holm_24_family": round(float(c["p_holm_24_family"]), 6),
                "mean_diff_specdual_minus_comp": round(float(c["mean_diff"]), 4),
                "ci95_lo": round(float(c["ci95_lo"]), 4),
                "ci95_hi": round(float(c["ci95_hi"]), 4),
                "cohens_dz": round(float(c["cohens_dz"]), 4),
                "cliffs_d": round(float(c["cliffs_d"]), 4),
                "nemenyi_cd_alpha05": round(float(st["nemenyi_cd_alpha05"]), 4),
                "verdict": c["verdict"],
            })
    pd.DataFrame(stat_rows).to_csv(TABLES_DIR / "method_stats_v3.csv", index=False)

    print("[make_method_summary_v3] Written all summary, presentation, and audit tables.")


if __name__ == "__main__":
    main()
