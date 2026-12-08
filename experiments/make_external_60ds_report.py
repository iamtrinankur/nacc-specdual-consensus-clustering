"""Generate results/external_60ds_comparison.md from results/external_60ds_raw.csv.

Produces:
  1. Discovered Method Inventory & Zero-Label-Leakage Verification
  2. Live Hardware Telemetry & Worker Configuration
  3. Overall Ranking Tables (fixed_k and unknown_k) across all 60 datasets
  4. Subgroup Tables (High-D Omics p>n, Clinical/UCI Tabular, Large-N >=10k, Synthetic)
  5. Full 60-Dataset Per-Dataset ARI Breakdown (fixed_k and unknown_k)
  6. Pairwise Wilcoxon Signed-Rank Tests with Holm-Bonferroni Correction (n=60 datasets)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "external_60ds_raw.csv"
TELEM_JSON = ROOT / "results" / "external_60ds_telemetry.json"
OUT_MD = ROOT / "results" / "external_60ds_comparison.md"


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def safe_wilcoxon(diff: np.ndarray) -> Tuple[float, float]:
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 0.0, 1.0
    res = wilcoxon(nz, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def prepare_itc_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["completed"] = df["status"] == "ok"
    df["ari_itc"] = np.where(df["completed"], df["ari"].fillna(0.0), 0.0)
    df["nmi_itc"] = np.where(df["completed"], df["nmi"].fillna(0.0), 0.0)
    return df


def summarize_mode(df_mode: pd.DataFrame, total_datasets: int) -> pd.DataFrame:
    """Compute dataset-level weighted overall summary table for one k_mode."""
    methods = sorted(df_mode["method"].unique())
    ds_means = (
        df_mode.groupby(["dataset", "method"], as_index=False)
        .agg(
            ari_itc=("ari_itc", "mean"),
            nmi_itc=("nmi_itc", "mean"),
            completed_runs=("completed", "sum"),
            planned_runs=("completed", "count"),
            family=("family", "first"),
        )
    )
    # Ranks per dataset descending by ari_itc
    ds_means["rank"] = ds_means.groupby("dataset")["ari_itc"].rank(ascending=False, method="average")

    # MAE |K-K_hat| and runtime over completed runs, dataset-averaged first
    ok_df = df_mode[df_mode["completed"]].copy()
    ok_ds = (
        ok_df.groupby(["dataset", "method"], as_index=False)
        .agg(k_mae=("k_abs_err", "mean"), rt=("runtime_sec", "mean"))
    )

    rows = []
    for m in methods:
        sub = ds_means[ds_means["method"] == m]
        sub_ok = ok_ds[ok_ds["method"] == m]
        comp_ds = int((sub["completed_runs"] > 0).sum())
        comp_runs = int(sub["completed_runs"].sum())
        plan_runs = int(sub["planned_runs"].sum())
        all_rt = df_mode[df_mode["method"] == m]["runtime_sec"].mean()
        rows.append({
            "Method": m,
            "Mean Rank": float(sub["rank"].mean()),
            "Mean ARI": float(sub["ari_itc"].mean()),
            "Median ARI": float(sub["ari_itc"].median()),
            "Mean NMI": float(sub["nmi_itc"].mean()),
            "|K-K_hat| MAE": float(sub_ok["k_mae"].mean()) if len(sub_ok) > 0 else float("nan"),
            "Mean Runtime": float(sub_ok["rt"].mean()) if len(sub_ok) > 0 else float(all_rt),
            "Completion Count": f"{comp_ds}/{total_datasets} ({comp_runs}/{plan_runs})",
            "_comp_ds": comp_ds,
        })
    out = pd.DataFrame(rows).sort_values(["Mean Rank", "Mean ARI"], ascending=[True, False]).reset_index(drop=True)
    return out


def wilcoxon_table(df_mode: pd.DataFrame, primary: str = "specdual_ec") -> pd.DataFrame:
    ds_piv = df_mode.groupby(["dataset", "method"])["ari_itc"].mean().unstack()
    fam_map = df_mode.groupby("method")["family"].first().to_dict()
    if primary not in ds_piv.columns:
        return pd.DataFrame()
    p_vals_arr = ds_piv[primary].to_numpy(dtype=np.float64)
    comps = [m for m in ds_piv.columns if m != primary]
    raw_rows = []
    p_raws = []
    for m in comps:
        c_arr = ds_piv[m].to_numpy(dtype=np.float64)
        diff = p_vals_arr - c_arr
        wins = int(np.sum(diff > 1e-12))
        ties = int(np.sum(np.abs(diff) <= 1e-12))
        losses = int(np.sum(diff < -1e-12))
        stat, p_raw = safe_wilcoxon(diff)
        p_raws.append(p_raw)
        raw_rows.append({
            "Comparator": m,
            "Family": fam_map.get(m, ""),
            "W / T / L": f"{wins} / {ties} / {losses}",
            "Mean dARI": float(np.mean(diff)),
            "Wilcoxon W": stat,
            "p_raw": p_raw,
        })
    p_holms = holm_adjust(p_raws)
    for r, ph in zip(raw_rows, p_holms):
        r["p_holm"] = ph
        if ph < 0.05:
            r["Verdict (a=0.05)"] = "specdual_ec BETTER" if r["Mean dARI"] > 0 else "specdual_ec WORSE"
        else:
            r["Verdict (a=0.05)"] = "no significant diff"
    res_df = pd.DataFrame(raw_rows).sort_values(["p_holm", "Mean dARI"], ascending=[True, False]).reset_index(drop=True)
    return res_df


def md_table(df: pd.DataFrame, float_cols: Dict[str, str] | None = None) -> str:
    float_cols = float_cols or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in float_cols:
                if pd.isna(v):
                    cells.append("N/A")
                else:
                    cells.append(format(float(v), float_cols[c]))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_per_dataset_table(df_mode: pd.DataFrame, method_order: List[str]) -> str:
    df_mode = df_mode.copy()
    if "used_landmark_wrapper" not in df_mode.columns:
        df_mode["used_landmark_wrapper"] = False
    agg = (
        df_mode.groupby(["dataset", "method"], as_index=False)
        .agg(
            ari_itc=("ari_itc", "mean"),
            ok_cnt=("completed", "sum"),
            statuses=("status", lambda s: ",".join(sorted(set(str(x) for x in s)))),
            lm=("used_landmark_wrapper", "any"),
        )
    )
    ds_meta = (
        df_mode.groupby("dataset", as_index=False)
        .agg(
            subgroup=("subgroup", "first"),
            n_samples=("n_samples", "max"),
            n_features_clean=("n_features_clean", "max"),
            k_true=("k_true", "first"),
        )
        .sort_values(["subgroup", "n_samples", "dataset"])
    )
    piv_ari = agg.pivot(index="dataset", columns="method", values="ari_itc")
    piv_st = agg.pivot(index="dataset", columns="method", values="statuses")
    piv_lm = agg.pivot(index="dataset", columns="method", values="lm")

    short_headers = ["dataset", "subgroup", "n", "p", "K"] + method_order
    lines = ["| " + " | ".join(short_headers) + " |", "| " + " | ".join("---" for _ in short_headers) + " |"]
    for _, mr in ds_meta.iterrows():
        ds = str(mr["dataset"])
        cells = [f"`{ds}`", str(mr["subgroup"]), str(int(mr["n_samples"])), str(int(mr["n_features_clean"])), str(int(mr["k_true"]))]
        for m in method_order:
            if m not in piv_ari.columns or pd.isna(piv_ari.loc[ds, m]):
                cells.append("-")
            else:
                st = str(piv_st.loc[ds, m])
                val = float(piv_ari.loc[ds, m])
                lm_mark = "†" if bool(piv_lm.loc[ds, m]) else ""
                if st == "ok":
                    cells.append(f"{val:.3f}{lm_mark}")
                elif "memory_limit" in st:
                    cells.append("MEM")
                elif "timeout" in st:
                    cells.append("TMO")
                elif "all_noise" in st:
                    cells.append("NOISE")
                else:
                    cells.append("ERR")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    df = pd.read_csv(RAW_CSV)
    df = prepare_itc_frame(df)
    telem = json.loads(TELEM_JSON.read_text(encoding="utf-8"))
    n_ds = int(df["dataset"].nunique())

    n_lm_runs = int(df["used_landmark_wrapper"].fillna(False).sum()) if "used_landmark_wrapper" in df.columns else 0
    lm_ds_list = sorted(df.loc[df["used_landmark_wrapper"].fillna(False), "dataset"].unique()) if "used_landmark_wrapper" in df.columns else []

    lines: List[str] = [
        "# External 60-Dataset Benchmark Comparison (`DMSC_GLS_Datasets.zip`)",
        "",
        f"Evaluated across **{n_ds} datasets** (`47` real cohorts + `13` synthetic datasets) without silent skipping.",
        "",
        "## 1. Discovered Methods & Zero-Label-Leakage Audit",
        "",
        "- **Primary Algorithm (`src/newalgo/specdual_ec.py`):** `specdual_ec` (`SpecDualEC(variant='full')`) + 3 matched ablations (`specdual_noscreen`, `specdual_uniform`, `specdual_euconly`). Supports both `fixed_k` (`n_clusters=k_true`) and `unknown_k` (`n_clusters=None` via single-pass cached spectral bank PAC + fixed-geometry Silhouette `q_score`).",
        "- **9 MP3 Comparison Baselines (`src/newalgo/baselines_v3.py`):** `sc3_bulk`, `gmm`, `agglomerative`, `kmeans`, `monti_cc`, `safe_hc`, `spectral`, `cohirf`, `hdbscan`. All 9 support both `fixed_k` and `unknown_k`.",
        "- **Key Legacy NACC & Linear-Time Comparators (`src/nacc/pipeline.py`, `src/extensions_v2/`):** `NACC_V6_filter`, `NACC_V6_hybrid`, `NACC_Auto` (encapsulating `G4`/`G5`/`G6` regime gating), and `NACC_Scalable` ($O(n)$ anchor-bipartite NACC). These support `fixed_k` (`n_clusters=k_true`). *(Note: redundant classical aliases `KMeans`, `GMM`, `Hierarchical_Ward`, `Spectral`, `NACC_V1` from MP1/MP2 map directly to the MP3 baselines above; bootstrap reliability auditors `NACC_G7_BootstrapFP` and `NACC_C4_BCaFP` are post-hoc CI estimators rather than standalone clusterers.)*",
        f"- **Exact vs. $O(n)$ Landmark Protocol:** All `54` datasets with $n \\le 3{{,}}000$ run the **exact unmodified algorithms** (`used_landmark_wrapper=False`). Strictly when $n > 3{{,}}000$ ({len(lm_ds_list)} cohorts: {', '.join(f'`{d}`' for d in lm_ds_list)}), quadratic $O(n^2)/O(n^3)$ methods (`specdual_*`, `sc3_bulk`, `safe_hc`, `monti_cc`, `spectral`, `agglomerative`, `NACC_V6_*`, `NACC_Auto`, plus `NACC_Scalable` for $n > 15{{,}}000$) activate a seed-matched **$O(n)$ Landmark Out-of-Sample wrapper** ($m = 1{{,}}500$ uniform landmarks, chunked nearest-centroid assignment, `{n_lm_runs}` total landmarked runs logged via `used_landmark_wrapper=True, landmark_m=1500`). Native $O(n)$ methods (`kmeans`, `gmm`, `cohirf`, `hdbscan`) run on full $N$, with a `2,000`-sample Silhouette evaluation for `kmeans`/`cohirf` under `unknown_k` when $n > 3{{,}}000$.",
        "- **Zero-Label-Leakage Verification:** Median imputation (`SimpleImputer`), zero-variance pruning (`std > 1e-12`), and `StandardScaler` are fit strictly on `X` alone (`preprocess_features`); `labels.csv` (`y_true`) is passed strictly post-hoc to `adjusted_rand_score` and `normalized_mutual_info_score` after `model.fit()` completes.",
        "",
        "## 2. Hardware Telemetry & Dynamic Worker Configuration",
        "",
        "| Telemetry Field | Measured Value |",
        "| :--- | :--- |",
        f"| Platform / Python | `{telem['platform']}` / `{telem['python']}` |",
        f"| CPU Cores | {telem['cpu_physical_cores']} physical / {telem['cpu_logical_cores']} logical |",
        f"| CPU Utilization at Start | {telem['cpu_util_percent']:.1f}% |",
        f"| System RAM | {telem['ram_total_gb']:.2f} GB total / {telem['ram_available_gb']:.2f} GB available ({telem['ram_used_percent']:.1f}% used) |",
        f"| CPU Temperature Sensors | {telem['cpu_temperature']} |",
        f"| GPU Telemetry | `{telem['gpu_telemetry']}` |",
        f"| BLAS Threads | `OMP={telem['blas_threads']['OMP_NUM_THREADS']}`, `MKL={telem['blas_threads']['MKL_NUM_THREADS']}`, `OPENBLAS={telem['blas_threads']['OPENBLAS_NUM_THREADS']}`, `NUMEXPR={telem['blas_threads']['NUMEXPR_NUM_THREADS']}` |",
        f"| Dynamic Workers | `workers={telem['workers_normal']}` for normal cohorts ($n < 1{{,}}700$, `3` seeds: `42..44`); `workers={telem['workers_large_n']}` (sequential subprocesses, `720s` timeout / `240s` `hdbscan` on $\\ge 50\\text{{k}}$, `5,400 MB` RSS cap) for $n \\ge 1{{,}}700$ (`2` seeds: `42..43`) |",
        "",
    ]

    # Failure / error audit summary
    fail_df = df[df["status"] != "ok"]
    lines.extend([
        "## 3. Non-Completed / Boundary Status Log (No Dataset Silently Skipped)",
        "",
        f"Total planned runs logged in `results/external_60ds_raw.csv`: **{len(df)}** (`{(df['status']=='ok').sum()}` `ok`, `{(df['status']=='all_noise').sum()}` `all_noise`, `{(df['status']=='memory_limit').sum()}` `memory_limit`, `{(df['status']=='timeout').sum()}` `timeout`, `{(df['status']=='error').sum()}` `error`).",
        "",
    ])
    if len(fail_df) > 0:
        fail_grp = (
            fail_df.groupby(["k_mode", "method", "status"], as_index=False)
            .agg(runs=("dataset", "count"), datasets=("dataset", lambda s: ", ".join(sorted(set(s)))))
        )
        lines.append(md_table(fail_grp))
        lines.append("")

    # Overall Ranking Tables (fixed_k and unknown_k)
    for k_idx, (k_mode, title_k) in enumerate([("fixed_k", "Fixed-$K$ (`n_clusters = k_true`, 17 Methods)"), ("unknown_k", "Unknown-$K$ (`n_clusters = None`, 13 Methods)")], start=1):
        sub_m = df[df["k_mode"] == k_mode]
        tab = summarize_mode(sub_m, n_ds).drop(columns=["_comp_ds"])
        lines.extend([
            f"## 4.{k_idx} Overall Ranking Table — {title_k}",
            "",
            "*Intent-to-Cluster (ITC): runs with `status != 'ok'` (`all_noise`, `memory_limit`, `timeout`, `error`) count as `ARI = 0`, `NMI = 0`. Dataset means are computed first so all 60 datasets carry equal weight `1/60`. `|K-K_hat| MAE` and `Mean Runtime` (in seconds) average over completed runs.*",
            "",
            md_table(tab, {
                "Mean Rank": ".2f",
                "Mean ARI": ".4f",
                "Median ARI": ".4f",
                "Mean NMI": ".4f",
                "|K-K_hat| MAE": ".3f",
                "Mean Runtime": ".2f",
            }),
            "",
        ])

    # Subgroup tables
    subgroups = [
        ("high_d_omics", "High-D Omics (`p > n`, 30 Real Cohorts)"),
        ("clinical_uci_tabular", "Clinical / UCI Tabular (`n < 10,000, p <= n`, 12 Real Cohorts)"),
        ("large_n", "Large-N (`n >= 10,000`, 5 Real Cohorts)"),
        ("synthetic", "Synthetic Suite (13 Cohorts)"),
    ]
    lines.extend(["## 5. Subgroup Comparison Tables", ""])
    for sg_key, sg_title in subgroups:
        sub_sg = df[df["subgroup"] == sg_key]
        sg_n = int(sub_sg["dataset"].nunique())
        lines.extend([f"### 5.{subgroups.index((sg_key, sg_title))+1} {sg_title}", ""])
        for k_mode in ("fixed_k", "unknown_k"):
            sub_k = sub_sg[sub_sg["k_mode"] == k_mode]
            if len(sub_k) == 0:
                continue
            tab_sg = summarize_mode(sub_k, sg_n).drop(columns=["_comp_ds"])
            lines.extend([
                f"**{k_mode}:**",
                "",
                md_table(tab_sg, {
                    "Mean Rank": ".2f",
                    "Mean ARI": ".4f",
                    "Median ARI": ".4f",
                    "Mean NMI": ".4f",
                    "|K-K_hat| MAE": ".3f",
                    "Mean Runtime": ".2f",
                }),
                "",
            ])

    # Pairwise Wilcoxon + Holm-Bonferroni
    lines.extend([
        "## 6. Pairwise Wilcoxon Signed-Rank Tests with Holm-Bonferroni Correction (`specdual_ec` vs. Each Baseline)",
        "",
        "*Unit of analysis: dataset-level mean ARI (ITC), `n = 60` datasets (also reported on `n = 55` cohorts with `n < 10,000` where `specdual_ec` is within RAM limits).*",
        "",
    ])
    for k_idx, k_mode in enumerate(("fixed_k", "unknown_k")):
        sub_m = df[df["k_mode"] == k_mode]
        wt_all = wilcoxon_table(sub_m, "specdual_ec")
        lines.extend([
            f"### 6.{2 * k_idx + 1} {k_mode} — All 60 Datasets (ITC, `n = 60`)",
            "",
            md_table(wt_all, {"Mean dARI": "+.4f", "Wilcoxon W": ".1f", "p_raw": ".4g", "p_holm": ".4g"}),
            "",
        ])
        sub_feas = sub_m[sub_m["subgroup"] != "large_n"]
        wt_feas = wilcoxon_table(sub_feas, "specdual_ec")
        lines.extend([
            f"### 6.{2 * k_idx + 2} {k_mode} — Non-Large-$N$ Feasible Cohorts (`n < 10,000`, `n = {sub_feas['dataset'].nunique()}`)",
            "",
            md_table(wt_feas, {"Mean dARI": "+.4f", "Wilcoxon W": ".1f", "p_raw": ".4g", "p_holm": ".4g"}),
            "",
        ])

    # Full 60-dataset per-dataset ARI breakdown
    lines.extend([
        "## 7. Full Per-Dataset ARI Breakdown (All 60 Datasets)",
        "",
        "*Note: `†` indicates $O(n)$ Landmark out-of-sample wrapper (`m = 1,500`, `used_landmark_wrapper=True`) applied strictly for $n > 3{{,}}000$ (`thyroid_ann`, `har`, `dry_bean`, `cifar10`, `covertype`, `unsw_nb15`; plus `NACC_Scalable` for $n > 15{{,}}000$). All $n \\le 3{{,}}000$ cohorts and native $O(n)$ baselines (`kmeans`, `gmm`, `cohirf`, `hdbscan`) ran on full $N$. Tags: `MEM` = RAM limit, `TMO` = timeout, `NOISE` = `hdbscan` all-noise (`ARI = 0.000` ITC).*",
        "",
    ])
    for k_idx, k_mode in enumerate(("fixed_k", "unknown_k"), start=1):
        sub_m = df[df["k_mode"] == k_mode]
        m_order = summarize_mode(sub_m, n_ds)["Method"].tolist()
        lines.extend([
            f"### 7.{k_idx} Per-Dataset Mean ARI — `{k_mode}`",
            "",
            build_per_dataset_table(sub_m, m_order),
            "",
        ])

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
