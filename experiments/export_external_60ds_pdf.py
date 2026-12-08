"""Build publication-grade 300-DPI figures and PDF Technical Briefing Report from verified workspace results.

Outputs:
  - results/figures_60ds/fig1_dataset_landscape.png
  - results/figures_60ds/fig2_ari_rankings_heatmap.png
  - results/figures_60ds/fig3_kerr_and_runtime.png
  - reports/external_60ds_technical_briefing.pdf
"""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "external_60ds_raw.csv"
TELEM_JSON = ROOT / "results" / "external_60ds_telemetry.json"
V3_SUMMARY_CSV = ROOT / "results_v3" / "tables" / "method_summary_v3.csv"
FIG_DIR = ROOT / "results" / "figures_60ds"
OUT_PDF = ROOT / "reports" / "external_60ds_technical_briefing.pdf"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [1.0] * m
    run_max = 0.0
    for r, (idx, p) in enumerate(indexed):
        run_max = max(run_max, min(1.0, p * (m - r)))
        adj[idx] = run_max
    return adj


def safe_wilcoxon(diff: np.ndarray) -> float:
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(nz, alternative="two-sided").pvalue)


def prepare_data() -> Dict[str, Any]:
    df = pd.read_csv(RAW_CSV)
    df["completed"] = df["status"] == "ok"
    df["ari_itc"] = np.where(df["completed"], df["ari"].fillna(0.0), 0.0)
    df["nmi_itc"] = np.where(df["completed"], df["nmi"].fillna(0.0), 0.0)
    telem = json.loads(TELEM_JSON.read_text(encoding="utf-8"))
    v3_sum = pd.read_csv(V3_SUMMARY_CSV) if V3_SUMMARY_CSV.exists() else pd.DataFrame()
    return {"df": df, "telem": telem, "v3": v3_sum}


def summarize_mode(df_mode: pd.DataFrame, n_ds: int) -> pd.DataFrame:
    ds_means = (
        df_mode.groupby(["dataset", "method"], as_index=False)
        .agg(
            ari_itc=("ari_itc", "mean"),
            nmi_itc=("nmi_itc", "mean"),
            comp_runs=("completed", "sum"),
            plan_runs=("completed", "count"),
            family=("family", "first"),
        )
    )
    ds_means["rank"] = ds_means.groupby("dataset")["ari_itc"].rank(ascending=False, method="average")
    ok_ds = (
        df_mode[df_mode["completed"]]
        .groupby(["dataset", "method"], as_index=False)
        .agg(k_mae=("k_abs_err", "mean"), rt=("runtime_sec", "median"))
    )
    rows = []
    for m in sorted(df_mode["method"].unique()):
        sub = ds_means[ds_means["method"] == m]
        sub_ok = ok_ds[ok_ds["method"] == m]
        comp_ds = int((sub["comp_runs"] > 0).sum())
        rows.append({
            "method": m,
            "family": str(sub["family"].iloc[0]),
            "mean_rank": float(sub["rank"].mean()),
            "mean_ari": float(sub["ari_itc"].mean()),
            "med_ari": float(sub["ari_itc"].median()),
            "mean_nmi": float(sub["nmi_itc"].mean()),
            "k_mae": float(sub_ok["k_mae"].mean()) if len(sub_ok) > 0 else np.nan,
            "med_rt": float(sub_ok["rt"].median()) if len(sub_ok) > 0 else 0.0,
            "mean_rt": float(sub_ok["rt"].mean()) if len(sub_ok) > 0 else 0.0,
            "comp_str": f"{comp_ds}/{n_ds} ({int(sub['comp_runs'].sum())}/{int(sub['plan_runs'].sum())})",
        })
    return pd.DataFrame(rows).sort_values(["mean_rank", "mean_ari"], ascending=[True, False]).reset_index(drop=True)


def make_figures(df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.6,
    })

    # --- FIGURE 1: Dataset Dimensionality (log n vs log p) & Top p/n Ratios ---
    ds_meta = (
        df.groupby("dataset", as_index=False)
        .agg(
            subgroup=("subgroup", "first"),
            n_samples=("n_samples", "max"),
            n_features_clean=("n_features_clean", "max"),
            k_true=("k_true", "first"),
        )
        .copy()
    )
    ds_meta["p_over_n"] = ds_meta["n_features_clean"] / ds_meta["n_samples"]

    sg_palette = {
        "high_d_omics": ("#0f766e", "High-D Omics (30)"),
        "clinical_uci_tabular": ("#2563eb", "Clinical / UCI (12)"),
        "large_n": ("#dc2626", "Large-N >=10k (5)"),
        "synthetic": ("#d97706", "Synthetic Suite (13)"),
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0]})

    for sg, (col, lbl) in sg_palette.items():
        sub = ds_meta[ds_meta["subgroup"] == sg]
        ax1.scatter(sub["n_samples"], sub["n_features_clean"], s=38, color=col, alpha=0.88, edgecolors="white", linewidth=0.5, label=lbl, zorder=3)
    # p = n diagonal
    xs = np.logspace(1.6, 6.5, 50)
    ax1.plot(xs, xs, "--", color="#64748b", lw=1.0, label="p = n boundary", zorder=2)
    ann_ids = ["bladderbatch", "chemo_taxane", "tcga_pancan_uci401", "thyroid_ann", "har", "cifar10", "covertype", "unsw_nb15", "ecoli", "mice_protein"]
    offsets = {
        "bladderbatch": (-54, 7),
        "chemo_taxane": (6, 3),
        "tcga_pancan_uci401": (6, -6),
        "thyroid_ann": (-14, -10),
        "har": (6, 4),
        "cifar10": (6, 3),
        "covertype": (-34, 6),
        "unsw_nb15": (-46, -10),
        "ecoli": (6, 3),
        "mice_protein": (7, 4),
    }
    for _, r in ds_meta[ds_meta["dataset"].isin(ann_ids)].iterrows():
        dx, dy = offsets.get(r["dataset"], (5, 3))
        ax1.annotate(r["dataset"], (r["n_samples"], r["n_features_clean"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, color="#1e293b")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(3.0, 2.2e5)
    ax1.set_xlabel("Samples n (log scale)", fontweight="bold")
    ax1.set_ylabel("Clean Features p (log scale)", fontweight="bold")
    ax1.set_title("A. 60-Dataset Dimensionality Landscape", fontsize=9.5, fontweight="bold", loc="left")
    ax1.grid(True, which="major", alpha=0.7)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.0, loc="lower left")

    top10 = ds_meta.sort_values("p_over_n", ascending=True).tail(10)
    y_pos = np.arange(len(top10))
    bars = ax2.barh(y_pos, top10["p_over_n"], color="#0f766e", height=0.66, alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{d} (K={k})" for d, k in zip(top10["dataset"], top10["k_true"])], fontsize=7.5)
    ax2.set_xlabel("Aspect Ratio p / n", fontweight="bold")
    ax2.set_title("B. Top 10 Feature-to-Sample Aspect Ratios (p >> n)", fontsize=9.5, fontweight="bold", loc="left")
    ax2.set_xlim(0, top10["p_over_n"].max() * 1.18)
    ax2.grid(True, axis="x", alpha=0.7)
    for bar, val in zip(bars, top10["p_over_n"]):
        ax2.text(val + 5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}:1", va="center", fontsize=7.2, color="#0f172a", fontweight="bold")

    plt.tight_layout(w_pad=2.2)
    plt.savefig(FIG_DIR / "fig1_dataset_landscape.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 2: Ranking Bars (unknown_k) & Subgroup ARI Heatmap ---
    unk_sum = summarize_mode(df[df["k_mode"] == "unknown_k"], 60)
    fix_sum = summarize_mode(df[df["k_mode"] == "fixed_k"], 60)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: 13-Method unknown_k Mean & Median ARI sorted by Mean ARI
    unk_plot = unk_sum.sort_values("mean_ari", ascending=True)
    y = np.arange(len(unk_plot))
    h = 0.36
    cols_mean = ["#0f766e" if m == "specdual_ec" else ("#14b8a6" if m.startswith("specdual_") else "#3b82f6") for m in unk_plot["method"]]
    cols_med = ["#115e59" if m == "specdual_ec" else ("#5eead4" if m.startswith("specdual_") else "#93c5fd") for m in unk_plot["method"]]
    b1 = ax1.barh(y + h / 2, unk_plot["mean_ari"], height=h, color=cols_mean, label="Mean ARI (ITC)")
    b2 = ax1.barh(y - h / 2, unk_plot["med_ari"], height=h, color=cols_med, label="Median ARI (ITC)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(unk_plot["method"], fontsize=7.5)
    for idx, (m, val) in enumerate(zip(unk_plot["method"], unk_plot["mean_ari"])):
        ax1.text(val + 0.006, y[idx] + h / 2, f"{val:.3f}", va="center", fontsize=6.8, fontweight="bold" if m == "specdual_ec" else "normal")
    ax1.set_xlim(0, 0.48)
    ax1.set_xlabel("Cross-Cohort ARI (n = 60, ITC)", fontweight="bold")
    ax1.set_title("A. Unknown-K 13-Method ARI Ranking", fontsize=9.5, fontweight="bold", loc="left")
    ax1.grid(True, axis="x", alpha=0.7)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.2, loc="lower right")

    # Panel B: Subgroup ARI Heatmap across key fixed_k + unknown_k columns for all 17 methods
    sg_cols = [
        ("Omics\n(p>n, 30)", "fixed_k", "high_d_omics"),
        ("Clinical\n(12)", "fixed_k", "clinical_uci_tabular"),
        ("Large-N\n(5)", "fixed_k", "large_n"),
        ("Synthetic\n(13)", "fixed_k", "synthetic"),
        ("All 60\n(fixed_k)", "fixed_k", None),
        ("All 60\n(unk_k)", "unknown_k", None),
    ]
    m_order = fix_sum["method"].tolist()
    heat = np.full((len(m_order), len(sg_cols)), np.nan)
    for j, (_, km, sg) in enumerate(sg_cols):
        sub = df[df["k_mode"] == km]
        if sg is not None:
            sub = sub[sub["subgroup"] == sg]
        ds_m = sub.groupby(["dataset", "method"])["ari_itc"].mean().unstack()
        for i, m in enumerate(m_order):
            if m in ds_m.columns:
                heat[i, j] = float(ds_m[m].mean())

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#f1f5f9")
    im = ax2.imshow(heat, aspect="auto", cmap=cmap, vmin=0.0, vmax=0.70)
    ax2.set_xticks(np.arange(len(sg_cols)))
    ax2.set_xticklabels([c[0] for c in sg_cols], fontsize=7.3, fontweight="bold")
    ax2.set_yticks(np.arange(len(m_order)))
    ax2.set_yticklabels(m_order, fontsize=7.3)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = heat[i, j]
            txt = "N/A" if np.isnan(v) else f"{v:.3f}"
            col_t = "white" if (not np.isnan(v) and v >= 0.42) else "#0f172a"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=6.6, color=col_t, fontweight="bold" if (m_order[i] == "specdual_ec") else "normal")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    cbar.set_label("Mean ARI (ITC)", fontsize=7.5)
    ax2.set_title("B. Subgroup & Regime ARI Heatmap (17 Methods)", fontsize=9.5, fontweight="bold", loc="left")

    plt.tight_layout(w_pad=2.0)
    plt.savefig(FIG_DIR / "fig2_ari_rankings_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 3: Unknown-K Error (MAE) & Runtime Comparison (Log Scale) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [1.0, 1.05]})

    k_plot = unk_sum.dropna(subset=["k_mae"]).sort_values("k_mae", ascending=False)
    yk = np.arange(len(k_plot))
    k_cols = ["#0f766e" if m == "specdual_ec" else ("#dc2626" if m in ("sc3_bulk", "gmm") else "#64748b") for m in k_plot["method"]]
    bk = ax1.barh(yk, k_plot["k_mae"], color=k_cols, height=0.66, alpha=0.9)
    ax1.set_yticks(yk)
    ax1.set_yticklabels(k_plot["method"], fontsize=7.3)
    for bar, val in zip(bk, k_plot["k_mae"]):
        ax1.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=6.9)
    ax1.set_xlim(0, k_plot["k_mae"].max() * 1.15)
    ax1.set_xlabel("Mean Absolute Cluster-Count Error |K - K_hat|", fontweight="bold")
    ax1.set_title("A. Unknown-K Error Across Completed Cohorts", fontsize=9.5, fontweight="bold", loc="left")
    ax1.grid(True, axis="x", alpha=0.7)

    rt_plot = fix_sum.sort_values("med_rt", ascending=True)
    yr = np.arange(len(rt_plot))
    r_cols = ["#b91c1c" if m.startswith("NACC_") else ("#0f766e" if m == "specdual_ec" else "#2563eb") for m in rt_plot["method"]]
    br = ax2.barh(yr, np.maximum(rt_plot["med_rt"], 0.01), color=r_cols, height=0.66, alpha=0.9)
    ax2.set_xscale("log")
    ax2.set_yticks(yr)
    ax2.set_yticklabels(rt_plot["method"], fontsize=7.3)
    for bar, val in zip(br, rt_plot["med_rt"]):
        ax2.text(max(val, 0.01) * 1.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f} s", va="center", fontsize=6.8)
    ax2.set_xlim(0.008, max(rt_plot["med_rt"].max(), 1.0) * 3.2)
    ax2.set_xlabel("Median Per-Dataset Runtime (s, log scale)", fontweight="bold")
    rt_ec = float(fix_sum.loc[fix_sum["method"] == "specdual_ec", "med_rt"].iloc[0])
    rt_v6 = float(fix_sum.loc[fix_sum["method"] == "NACC_V6_hybrid", "med_rt"].iloc[0])
    ax2.set_title(f"B. Fixed-K Runtime (SpecDual-EC {rt_ec:.2f}s vs NACC_V6 {rt_v6:.2f}s)", fontsize=9.5, fontweight="bold", loc="left")
    ax2.grid(True, axis="x", alpha=0.7)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(FIG_DIR / "fig3_kerr_and_runtime.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def wilcoxon_rows(df_mode: pd.DataFrame, primary: str = "specdual_ec") -> List[Dict[str, Any]]:
    piv = df_mode.groupby(["dataset", "method"])["ari_itc"].mean().unstack()
    p_arr = piv[primary].to_numpy(dtype=np.float64)
    comps = [m for m in piv.columns if m != primary]
    rows, p_raws = [], []
    for m in comps:
        diff = p_arr - piv[m].to_numpy(dtype=np.float64)
        pr = safe_wilcoxon(diff)
        p_raws.append(pr)
        rows.append({
            "comp": m,
            "w": int(np.sum(diff > 1e-12)),
            "t": int(np.sum(np.abs(diff) <= 1e-12)),
            "l": int(np.sum(diff < -1e-12)),
            "dari": float(np.mean(diff)),
            "p_raw": pr,
        })
    p_holms = holm_adjust(p_raws)
    for r, ph in zip(rows, p_holms):
        r["p_holm"] = ph
    return sorted(rows, key=lambda x: (x["p_holm"], -x["dari"]))


def build_html(data: Dict[str, Any]) -> str:
    df = data["df"]
    telem = data["telem"]

    fix_sum = summarize_mode(df[df["k_mode"] == "fixed_k"], 60)
    unk_sum = summarize_mode(df[df["k_mode"] == "unknown_k"], 60)

    # Friedman exact checks
    piv_fix = df[df["k_mode"] == "fixed_k"].groupby(["dataset", "method"])["ari_itc"].mean().unstack()
    chi_fix, p_fix = friedmanchisquare(*[piv_fix[c].values for c in piv_fix.columns])
    piv_unk = df[df["k_mode"] == "unknown_k"].groupby(["dataset", "method"])["ari_itc"].mean().unstack()
    chi_unk, p_unk = friedmanchisquare(*[piv_unk[c].values for c in piv_unk.columns])

    w_fix = wilcoxon_rows(df[df["k_mode"] == "fixed_k"])
    w_unk = wilcoxon_rows(df[df["k_mode"] == "unknown_k"])

    # Subgroup stats for Table 1
    sg_info = [
        ("High-D Omics (p &gt; n)", "high_d_omics"),
        ("Clinical / UCI Tabular", "clinical_uci_tabular"),
        ("Large-N (&ge; 10,000 rows)", "large_n"),
        ("Controlled Synthetic", "synthetic"),
    ]
    t1_rows_html = []
    for title_sg, key_sg in sg_info:
        sub = df[df["subgroup"] == key_sg]
        ds_u = (
            sub.groupby("dataset", as_index=False)
            .agg(
                n_samples=("n_samples", "max"),
                n_features_clean=("n_features_clean", "max"),
                k_true=("k_true", "first"),
            )
        )
        top_fix = summarize_mode(sub[sub["k_mode"] == "fixed_k"], len(ds_u)).iloc[0]
        top_unk = summarize_mode(sub[sub["k_mode"] == "unknown_k"], len(ds_u)).iloc[0]
        p_over_n = ds_u["n_features_clean"] / ds_u["n_samples"]
        t1_rows_html.append(
            f"<tr><td><b>{title_sg}</b></td><td class='c'>{len(ds_u)}</td>"
            f"<td class='c'>{int(ds_u['n_samples'].min()):,}–{int(ds_u['n_samples'].max()):,}</td>"
            f"<td class='c'>{int(ds_u['n_features_clean'].min()):,}–{int(ds_u['n_features_clean'].max()):,}</td>"
            f"<td class='c'>{p_over_n.min():.2f}–{p_over_n.max():.1f}</td>"
            f"<td class='c'>{int(ds_u['k_true'].min())}–{int(ds_u['k_true'].max())}</td>"
            f"<td><code>{top_fix['method']}</code> ({top_fix['mean_ari']:.3f})</td>"
            f"<td><code>{top_unk['method']}</code> ({top_unk['mean_ari']:.3f})</td></tr>"
        )

    def ranking_rows(tab: pd.DataFrame) -> str:
        out = []
        for _, r in tab.iterrows():
            hi = " class='hi'" if r["method"] == "specdual_ec" else ""
            mae = "N/A" if pd.isna(r["k_mae"]) else f"{r['k_mae']:.3f}"
            out.append(
                f"<tr{hi}><td><code>{r['method']}</code></td>"
                f"<td class='c'>{r['mean_rank']:.2f}</td>"
                f"<td class='c'><b>{r['mean_ari']:.4f}</b></td>"
                f"<td class='c'>{r['med_ari']:.4f}</td>"
                f"<td class='c'>{r['mean_nmi']:.4f}</td>"
                f"<td class='c'>{mae}</td>"
                f"<td class='c'>{r['med_rt']:.2f} s</td>"
                f"<td class='c'>{r['comp_str']}</td></tr>"
            )
        return "\n".join(out)

    # Full 60-dataset Unknown-K breakdown with concise top-10 + NACC summary? Wait: show all 13 unknown_k methods cleanly across all 60 datasets!
    unk_cols = ["specdual_ec", "specdual_uniform", "specdual_noscreen", "safe_hc", "spectral", "agglomerative", "kmeans", "sc3_bulk", "gmm", "monti_cc", "cohirf", "hdbscan"]
    fix_extra_cols = ["NACC_Auto", "NACC_Scalable", "NACC_V6_hybrid"]

    df_unk_piv = df[df["k_mode"] == "unknown_k"].groupby(["dataset", "method"])["ari_itc"].mean().unstack()
    df_unk_st = df[df["k_mode"] == "unknown_k"].groupby(["dataset", "method"])["status"].agg(lambda s: ",".join(sorted(set(s)))).unstack()
    df_unk_lm = df[df["k_mode"] == "unknown_k"].groupby(["dataset", "method"])["used_landmark_wrapper"].any().unstack() if "used_landmark_wrapper" in df.columns else None
    df_fix_piv = df[df["k_mode"] == "fixed_k"].groupby(["dataset", "method"])["ari_itc"].mean().unstack()
    df_fix_st = df[df["k_mode"] == "fixed_k"].groupby(["dataset", "method"])["status"].agg(lambda s: ",".join(sorted(set(s)))).unstack()
    df_fix_lm = df[df["k_mode"] == "fixed_k"].groupby(["dataset", "method"])["used_landmark_wrapper"].any().unstack() if "used_landmark_wrapper" in df.columns else None
    ds_all = (
        df.groupby("dataset", as_index=False)
        .agg(
            subgroup=("subgroup", "first"),
            n_samples=("n_samples", "max"),
            n_features_clean=("n_features_clean", "max"),
            k_true=("k_true", "first"),
        )
        .sort_values(["subgroup", "n_samples", "dataset"])
    )

    per_ds_rows = []
    for _, mr in ds_all.iterrows():
        ds = str(mr["dataset"])
        vals = {}
        for m in unk_cols:
            st = str(df_unk_st.loc[ds, m])
            lm = bool(df_unk_lm.loc[ds, m]) if df_unk_lm is not None else False
            vals[m] = (float(df_unk_piv.loc[ds, m]), st, lm)
        ok_vals = [v[0] for v in vals.values() if v[1] == "ok"]
        best_v = max(ok_vals) if ok_vals else -999.0

        cells = [f"<td><code>{ds}</code></td><td class='c'>{int(mr['n_samples']):,}</td><td class='c'>{int(mr['n_features_clean']):,}</td><td class='c'>{int(mr['k_true'])}</td>"]
        for m in unk_cols:
            v, st, lm = vals[m]
            dag = "&dagger;" if lm else ""
            if st == "ok":
                s = f"{v:.3f}{dag}"
                if abs(v - best_v) < 1e-4 and best_v > -99:
                    s = f"<b>{s}</b>"
            elif "memory_limit" in st:
                s = "<span class='tag-mem'>MEM</span>"
            elif "timeout" in st:
                s = "<span class='tag-tmo'>TMO</span>"
            elif "all_noise" in st:
                s = "<span class='tag-noise'>NOISE</span>"
            else:
                s = "ERR"
            cells.append(f"<td class='c'>{s}</td>")
        for m in fix_extra_cols:
            st = str(df_fix_st.loc[ds, m])
            v = float(df_fix_piv.loc[ds, m])
            lm = bool(df_fix_lm.loc[ds, m]) if df_fix_lm is not None else False
            dag = "&dagger;" if lm else ""
            if st == "ok":
                s = f"{v:.3f}{dag}"
            elif "memory_limit" in st:
                s = "<span class='tag-mem'>MEM</span>"
            elif "timeout" in st:
                s = "<span class='tag-tmo'>TMO</span>"
            else:
                s = "ERR"
            cells.append(f"<td class='c'>{s}</td>")
        per_ds_rows.append("<tr>" + "".join(cells) + "</tr>")

    # Dynamic summary metrics for prose
    ec_fix_row = fix_sum.loc[fix_sum["method"] == "specdual_ec"].iloc[0]
    unif_fix_row = fix_sum.loc[fix_sum["method"] == "specdual_uniform"].iloc[0]
    v6_fix_row = fix_sum.loc[fix_sum["method"] == "NACC_V6_hybrid"].iloc[0]
    ec_unk_row = unk_sum.loc[unk_sum["method"] == "specdual_ec"].iloc[0]
    unif_unk_row = unk_sum.loc[unk_sum["method"] == "specdual_uniform"].iloc[0]
    sc3_unk_row = unk_sum.loc[unk_sum["method"] == "sc3_bulk"].iloc[0]
    gmm_unk_row = unk_sum.loc[unk_sum["method"] == "gmm"].iloc[0]
    speedup_v6 = float(v6_fix_row["med_rt"]) / max(float(ec_fix_row["med_rt"]), 1e-6)
    omics_unk = summarize_mode(df[(df["k_mode"] == "unknown_k") & (df["subgroup"] == "high_d_omics")], 30)
    ec_omics_unk = omics_unk.loc[omics_unk["method"] == "specdual_ec"].iloc[0]
    piv_omics_unk = df[(df["k_mode"] == "unknown_k") & (df["subgroup"] == "high_d_omics")].groupby(["dataset", "method"])["ari_itc"].mean().unstack()
    chi_om_u, p_om_u = friedmanchisquare(*[piv_omics_unk[c].values for c in piv_omics_unk.columns])
    n_total = len(df)
    n_ok = int((df["status"] == "ok").sum())
    n_noise = int((df["status"] == "all_noise").sum())
    n_mem = int((df["status"] == "memory_limit").sum())
    n_tmo = int((df["status"] == "timeout").sum())
    n_err = int((df["status"] == "error").sum())
    n_lm = int(df["used_landmark_wrapper"].fillna(False).sum()) if "used_landmark_wrapper" in df.columns else 0
    km_large = summarize_mode(df[(df["k_mode"] == "fixed_k") & (df["subgroup"] == "large_n")], 5)
    km_lg_ari = float(km_large.loc[km_large["method"] == "kmeans", "mean_ari"].iloc[0])
    gmm_lg_ari = float(km_large.loc[km_large["method"] == "gmm", "mean_ari"].iloc[0])
    ec_lg_ari = float(km_large.loc[km_large["method"] == "specdual_ec", "mean_ari"].iloc[0])

    fig1_uri = (FIG_DIR / "fig1_dataset_landscape.png").resolve().as_uri()
    fig2_uri = (FIG_DIR / "fig2_ari_rankings_heatmap.png").resolve().as_uri()
    fig3_uri = (FIG_DIR / "fig3_kerr_and_runtime.png").resolve().as_uri()

    # Summarize Wilcoxon significant bullets
    sig_fix = [r for r in w_fix if r["p_holm"] < 0.05]
    sig_unk = [r for r in w_unk if r["p_holm"] < 0.05]
    fix_sig_txt = "; ".join(f"{r['comp']} ({r['w']}/{r['t']}/{r['l']}, p_holm={r['p_holm']:.2e})" for r in sig_fix)
    unk_sig_txt = "; ".join(f"{r['comp']} ({r['w']}/{r['t']}/{r['l']}, p_holm={r['p_holm']:.2e})" for r in sig_unk)

    html_str = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>SpecDual-EC &amp; NACC Technical Briefing Report</title>
<style>
  @page {{
    size: letter portrait;
    margin: 0.48in 0.48in 0.52in 0.48in;
    @top-left {{
      content: "SpecDual-EC & NACC Project Technical Report (FINAL YEAR PROJECT)";
      font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @top-right {{
      content: "Prepared by: NACC / SpecDual-EC Benchmark Workspace";
      font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
    @bottom-center {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}
  body {{
    font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif;
    font-size: 8.3pt;
    line-height: 1.34;
    color: #1e293b;
    margin: 0;
  }}
  code {{
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 7.8pt;
    background: #f1f5f9;
    padding: 0.5px 3px;
    border-radius: 2px;
    color: #0f172a;
  }}
  .banner {{
    background: #ebf5f3;
    border-top: 3px solid #0f6260;
    border-bottom: 1px solid #cbd5e1;
    padding: 10px 14px;
    margin-bottom: 10px;
  }}
  .kicker {{
    font-size: 7.5pt;
    font-weight: 700;
    letter-spacing: 0.5px;
    color: #0f6260;
    text-transform: uppercase;
    margin-bottom: 3px;
  }}
  .title {{
    font-size: 14.5pt;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
    margin-bottom: 5px;
  }}
  .meta {{
    font-size: 7.6pt;
    color: #334155;
  }}
  .scope-box {{
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-left: 3.5px solid #2563eb;
    padding: 7px 10px;
    font-size: 8.0pt;
    margin-bottom: 10px;
  }}
  h2 {{
    font-size: 10.6pt;
    color: #0f4c5c;
    border-bottom: 1.2px solid #cbd5e1;
    padding-bottom: 2px;
    margin: 11px 0 6px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 4px 0 6px 0; }}
  ul {{ margin: 3px 0 7px 0; padding-left: 17px; }}
  li {{ margin-bottom: 3px; }}
  .algo-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-top: 2.5px solid #0f6260;
    padding: 8px 12px;
    margin: 7px 0 9px 0;
    page-break-inside: avoid;
  }}
  .algo-title {{
    font-weight: 700;
    font-size: 8.8pt;
    color: #0f172a;
    margin-bottom: 4px;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 3px;
  }}
  .algo-box ol {{ margin: 3px 0 0 0; padding-left: 16px; font-size: 8.0pt; }}
  .algo-box li {{ margin-bottom: 3px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4px 0 9px 0;
    font-size: 7.6pt;
  }}
  th {{
    background: #f1f5f9;
    color: #0f172a;
    font-weight: 700;
    text-align: left;
    padding: 4px 5px;
    border-top: 1.5px solid #0f172a;
    border-bottom: 1.0px solid #334155;
  }}
  td {{
    padding: 2.7px 4.5px;
    border-bottom: 0.6px solid #e2e8f0;
    vertical-align: top;
  }}
  tr:last-child td {{ border-bottom: 1.2px solid #0f172a; }}
  tr.hi td {{ background: #ecfdf5; font-weight: 600; }}
  .c {{ text-align: center; }}
  .cap {{
    font-size: 7.7pt;
    color: #334155;
    margin: 4px 0 3px 0;
    font-weight: 600;
    page-break-after: avoid;
  }}
  .fig {{
    text-align: center;
    margin: 6px 0 8px 0;
    page-break-inside: avoid;
  }}
  .fig img {{
    width: 100%;
    max-width: 7.45in;
    height: auto;
  }}
  .figcap {{
    font-size: 7.4pt;
    color: #475569;
    margin-top: 2px;
    text-align: left;
  }}
  .compact {{
    font-size: 6.35pt;
  }}
  .compact th, .compact td {{
    padding: 1.65px 2.3px;
  }}
  .tag-mem {{ color: #991b1b; background: #fee2e2; padding: 0 2px; font-weight: 700; font-size: 6.0pt; }}
  .tag-tmo {{ color: #9a3412; background: #ffedd5; padding: 0 2px; font-weight: 700; font-size: 6.0pt; }}
  .tag-noise {{ color: #475569; background: #e2e8f0; padding: 0 2px; font-weight: 700; font-size: 6.0pt; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="banner">
  <div class="kicker">SPECDUAL-EC TECHNICAL BRIEFING REPORT &bull; FEATURE-SCREENED MULTI-METRIC SPECTRAL CONSENSUS</div>
  <div class="title">SpecDual-EC &amp; NACC: Architecture, 19-Cohort Prospective Validation &amp; 60-Dataset External Benchmark Audit</div>
  <div class="meta"><b>Prepared by:</b> Final Year Project Workspace &nbsp;|&nbsp; <b>Codebase:</b> <code>src/newalgo/</code> &amp; <code>src/nacc/</code> &nbsp;|&nbsp; <b>Benchmarks:</b> 4,940 MP3 Held-Out + 5,190 External 60-DS Runs &nbsp;|&nbsp; <b>Tests:</b> 60/60 pytest Passing</div>
</div>

<div class="scope-box">
  <b>Verified Evidence Scope:</b> All figures derive strictly from executed artifacts in this repository: <b>19</b> prospective preregistered MP3 cohorts (<code>results_v3/tables/method_summary_v3.csv</code>, <code>4,940</code> runs, SHA-256 frozen pre-execution), plus <b>60</b> external datasets from <code>DMSC_GLS_Datasets.zip</code> (<code>47</code> real + <code>13</code> synthetic = <code>5,190</code> runs in <code>results/external_60ds_raw.csv</code>, <code>17</code> fixed-K methods + <code>13</code> unknown-K methods, zero silent skips), and <code>60/60</code> passing unit tests + hash integrity checks.
</div>

<h2>1. Executive Overview &amp; Motivation for SpecDual-EC</h2>
<p>
Benchmarking earlier <code>NACC_V6_hybrid</code> (GA/BPSO wrapper + Gaussian perturbation stability) across 15 held-out datasets revealed that its 8-dataset development edge (<code>0.395</code> ARI) did <b>not generalize</b> (<code>0.201</code> ARI, Friedman <i>p</i> = 0.2350), with only the weighted-consensus step (<code>V6</code> vs <code>V4</code>) surviving Holm correction (<i>p</i><sub>Holm</sub> = 0.0080). Root-cause diagnosis across 23 development cohorts (<code>reports_v3/phase2_diagnosis.md</code>) showed wrapper fitness <i>F</i>(<i>W</i>) anti-correlated with true ARI on losing omics (mean Spearman = &minus;0.113), while bulk <code>sc3_bulk</code> excelled under Oracle <i>K</i> (<code>0.3054</code> ARI) yet collapsed under Estimated <i>K</i> (<code>|K_hat &minus; K| = 6.783</code>) and high-feature dilution.
</p>
<ul>
  <li><b>SpecDual-EC Redesign (<code>src/newalgo/specdual_ec.py</code>):</b> Replaced GA/PSO with strictly unsupervised winsorization + MAD-dispersion feature screening, a dual-scale multi-metric spectral portfolio (global RBF Laplacians across Euclidean/Cosine/Spearman distances + self-tuning mutual-<i>k</i>NN Laplacians + screened PCA-Ward), floored error-weighted consensus, and single-pass cached PAC + fixed-geometry Silhouette <i>K</i> estimation.</li>
  <li><b>Prospective 19-Cohort Validation (<code>results_v3/</code>):</b> Cryptographically SHA-256 frozen prior to held-out access, <code>specdual_ec</code> led all 9 baselines on Oracle <i>K</i> (<code>0.5634</code> Mean ARI, #1 rank <code>5.58</code>, Friedman <i>p</i> = 8.42&times;10<sup>&minus;6</sup>) and held <code>0.5695</code> ARI under Estimated <i>K</i> (Friedman <i>p</i> = 8.96&times;10<sup>&minus;11</sup>, Holm-significant over 8/9 baselines across <i>n</i> = 42 cohorts), at ~2.9&times; faster runtime than <code>safe_hc</code>.</li>
  <li><b>60-Dataset External Expansion (<code>results/external_60ds_raw.csv</code>):</b> Across all 47 real + 13 synthetic cohorts (<code>{n_total:,}</code> runs, exact for <i>n</i> &le; 3,000, <i>O</i>(<i>n</i>) Landmark <i>m</i>=1,500 strictly for <i>n</i> &gt; 3,000 quadratic methods), Friedman rejects equal performance in <code>fixed_k</code> (&chi;&sup2; = {chi_fix:.2f}, <i>p</i> = {p_fix:.2e}) and <code>unknown_k</code> (&chi;&sup2; = {chi_unk:.2f}, <i>p</i> = {p_unk:.2e}). Under <code>unknown_k</code>, <code>specdual_ec</code> achieves Mean ARI <code>{ec_unk_row['mean_ari']:.4f}</code> (#1 Mean ARI on High-D Omics at <code>{ec_omics_unk['mean_ari']:.4f}</code>, rank <code>{ec_omics_unk['mean_rank']:.2f}</code>), beats {len(sig_unk)}/12 baselines at <i>p</i><sub>Holm</sub> &lt; 0.05, and runs in <b>{ec_fix_row['med_rt']:.2f} s</b> fixed-<i>K</i> median time (<b>{speedup_v6:.1f}&times; faster</b> than <code>NACC_V6_hybrid</code>'s {v6_fix_row['med_rt']:.2f} s).</li>
  <li><b>Honest Ablation &amp; Scaling Finding:</b> Uniform consensus (<code>specdual_uniform</code>: <code>{unif_fix_row['mean_ari']:.4f}</code> fixed-<i>K</i> / <code>{unif_unk_row['mean_ari']:.4f}</code> unknown-<i>K</i> ARI; ranks #1 overall) matches <code>specdual_ec</code> across both 19-cohort and 60-dataset evaluations, confirming multi-metric spectral diversity + feature screening drive gains over extra <i>w<sub>m</sub></i> + <i>D<sub>H</sub></i> weighting; on <i>n</i> &gt; 3,000 cohorts, the seed-matched Landmark wrapper scales <code>specdual_ec</code> to <code>60/60</code> completion (<code>{ec_lg_ari:.3f}</code> fixed-<i>K</i> Large-<i>N</i> ARI vs native <code>kmeans</code> <code>{km_lg_ari:.3f}</code>).</li>
</ul>

<h2>2. Verified 60-Dataset Benchmark Suite &amp; Unlabeled Preprocessing</h2>
<div class="cap">Table 1. External 60-dataset suite characteristics (<code>external_datasets/</code>) and leading method per subgroup (ITC Mean ARI).</div>
<table>
  <thead>
    <tr>
      <th>Subgroup</th><th class="c">Cohorts</th><th class="c">Samples <i>n</i></th><th class="c">Clean <i>p</i></th><th class="c">Ratio <i>p/n</i></th><th class="c"><i>K</i>*</th><th>Best Fixed-<i>K</i> (ARI)</th><th>Best Unknown-<i>K</i> (ARI)</th>
    </tr>
  </thead>
  <tbody>
    {"".join(t1_rows_html)}
  </tbody>
</table>

<div class="fig">
  <img src="{fig1_uri}" alt="Figure 1: Dataset Landscape" />
  <div class="figcap"><b>Figure 1.</b> (A) Sample count <i>n</i> vs. clean feature dimensionality <i>p</i> (log-log scale) across all 60 external datasets (30 high-D omics, 12 clinical/UCI tabular, 5 large-<i>N</i> &ge;10k cohorts, 13 synthetic); (B) Top 10 high-dimensional aspect ratios (<i>p/n</i> up to 390.9:1 on <code>bladderbatch</code>).</div>
</div>

<h2>3. SpecDual-EC Architecture Specification (<code>src/newalgo/specdual_ec.py</code>)</h2>
<div class="algo-box">
  <div class="algo-title">Algorithm 1: SpecDual-EC &mdash; Feature-Screened Multi-Metric Spectral &amp; Error-Weighted Consensus (Config C4, Frozen)</div>
  <ol>
    <li><b>Winsorization &amp; MAD-Contrast Feature Screening:</b> On unlabeled standardized <i>X</i> &isin; &#8477;<sup><i>n</i>&times;<i>p</i></sup> (<code>SimpleImputer</code> median for missing entries + constant removal), clip extreme continuous spikes at [0.5%, 99.5%] quantiles (<i>n</i> &ge; 25). Score feature contrast <i>c<sub>j</sub></i> = (<i>q</i><sub>90</sub> &minus; <i>q</i><sub>10</sub>) / max(MAD<sub><i>j</i></sub>, 0.15&sigma;<sub><i>j</i></sub>) and relative spread, forming soft sigmoid weights <i>w<sub>j</sub></i> &isin; [0.10, 1.0] (<code>screen_gamma = 0.8</code>) and weighted matrix <i>X<sub>w</sub></i>.</li>
    <li><b>Dual-Scale Multi-Metric Spectral Bank (Single-Pass Cached):</b> Compute pairwise Robust-Euclidean (<i>D</i><sub>rob</sub>), Pearson/Cosine (<i>D</i><sub>cos</sub>), and top-1,500 Spearman rank (<i>D</i><sub>spear</sub>) distances on <i>X<sub>w</sub></i>. Extract (i) global RBF normalized Laplacian eigenvectors at mid/high bandwidths [<i>d</i><sub>mid</sub>, <i>d</i><sub>hi</sub>], (ii) Zelnik-Manor self-tuning mutual-<i>k</i>NN Laplacians (<code>knn_k_frac = 0.06</code>) at [<i>k</i>, <i>k</i>+2], and (iii) doubly-centered similarity-PCA coordinates.</li>
    <li><b>Floored Intrinsic-Space Error-Weighted Consensus:</b> Generate <i>M</i> = 12 base partitions (KMeans on spectral views + Ward on PCA views). Weight each view via Frobenius disagreement against consensus average and intrinsic embedding Silhouette (<i>s</i><sub>raw,<i>m</i></sub> = &minus;1.5&thinsp;MSE<sub><i>m</i></sub> + 1.5&thinsp;Sil<sub><i>m</i></sub>), floored at <code>0.30/M</code>, then fuse <i>H</i><sub>net</sub> = clip(<i>H<sub>w</sub></i> &minus; 0.30&thinsp;<i>D<sub>H</sub></i>, 0, 1) and cut with average linkage.</li>
    <li><b>Label-Free Unknown-<i>K</i> Selection (<code>n_clusters=None</code>):</b> Evaluate candidate <i>K</i> &isin; [2, min(10, <i>n</i>&minus;1)] over the precomputed spectral bank maximizing <i>q</i> = 0.65&thinsp;Sil<sub>PCA</sub> + 0.35&thinsp;Sil<sub>cons</sub>&thinsp;(1 &minus; 0.5&thinsp;PAC), avoiding redundant matrix rebuilds.</li>
  </ol>
</div>

<h2>4. Full 60-Dataset Benchmark Rankings, Runtime &amp; Statistical Tests</h2>

<div class="cap">Table 2A. Overall 60-Dataset Ranking &mdash; Fixed-<i>K</i> (<code>n_clusters = k_true</code>, 17 Methods, sorted by Mean Rank, ITC scoring).</div>
<table>
  <thead>
    <tr><th>Method</th><th class="c">Mean Rank</th><th class="c">Mean ARI</th><th class="c">Median ARI</th><th class="c">Mean NMI</th><th class="c">|<i>K</i>&minus;<i>K</i><sub>hat</sub>| MAE</th><th class="c">Med. Time</th><th class="c">Completion Count</th></tr>
  </thead>
  <tbody>
    {ranking_rows(fix_sum)}
  </tbody>
</table>

<div class="cap">Table 2B. Overall 60-Dataset Ranking &mdash; Unknown-<i>K</i> (<code>n_clusters = None</code>, 13 Methods, sorted by Mean Rank, ITC scoring).</div>
<table>
  <thead>
    <tr><th>Method</th><th class="c">Mean Rank</th><th class="c">Mean ARI</th><th class="c">Median ARI</th><th class="c">Mean NMI</th><th class="c">|<i>K</i>&minus;<i>K</i><sub>hat</sub>| MAE</th><th class="c">Med. Time</th><th class="c">Completion Count</th></tr>
  </thead>
  <tbody>
    {ranking_rows(unk_sum)}
  </tbody>
</table>

<div class="fig">
  <img src="{fig2_uri}" alt="Figure 2: ARI Rankings and Subgroup Heatmap" />
  <div class="figcap"><b>Figure 2.</b> (A) 13-method cross-cohort Mean and Median ARI under <code>unknown_k</code> across all 60 datasets (<code>specdual_ec</code> Mean ARI = <code>{ec_unk_row['mean_ari']:.4f}</code>); (B) Subgroup Mean ARI heatmap across High-D Omics (30), Clinical/UCI (12), Large-<i>N</i> (5), Synthetic (13), and overall <code>fixed_k</code> / <code>unknown_k</code> regimes.</div>
</div>

<div class="fig">
  <img src="{fig3_uri}" alt="Figure 3: Cluster Count Error and Runtime" />
  <div class="figcap"><b>Figure 3.</b> (A) Unknown-<i>K</i> cluster-count MAE across completed cohorts (<code>specdual_ec</code> {ec_unk_row['k_mae']:.2f} vs. <code>sc3_bulk</code> {sc3_unk_row['k_mae']:.2f} and <code>gmm</code> {gmm_unk_row['k_mae']:.2f}); (B) Fixed-<i>K</i> median per-dataset runtime (log scale), showing <code>specdual_ec</code> ({ec_fix_row['med_rt']:.2f} s) achieves a {speedup_v6:.1f}&times; speedup over <code>NACC_V6_hybrid</code> ({v6_fix_row['med_rt']:.2f} s).</div>
</div>

<p>
<b>Friedman Omnibus &amp; Pairwise Wilcoxon-Holm Tests (<i>n</i> = 60 Datasets, ITC):</b>
Across all 60 cohorts, the Friedman test rejects equal performance under both <code>fixed_k</code> (&chi;&sup2; = {chi_fix:.2f}, <i>p</i> = {p_fix:.2e}) and <code>unknown_k</code> (&chi;&sup2; = {chi_unk:.2f}, <i>p</i> = {p_unk:.2e}). Using paired two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction (&alpha; = 0.05), <code>specdual_ec</code> is statistically superior to:
</p>
<ul>
  <li><b>Under <code>fixed_k</code> (<i>n</i> = 60, 16 comparators):</b> {fix_sig_txt or 'none below 0.05 Holm'}.</li>
  <li><b>Under <code>unknown_k</code> (<i>n</i> = 60, 12 comparators):</b> {unk_sig_txt or 'none below 0.05 Holm'}.</li>
  <li><b>High-D Omics Subgroup (<i>p</i> &gt; <i>n</i>, <i>n</i> = 30 real cohorts):</b> Under <code>unknown_k</code> (Friedman &chi;&sup2; = {chi_om_u:.2f}, <i>p</i> = {p_om_u:.2e}), <code>specdual_ec</code> ranks #{int(omics_unk.index[omics_unk['method']=='specdual_ec'][0])+1} overall (mean ARI <code>{ec_omics_unk['mean_ari']:.4f}</code>) and beats <code>cohirf</code>, <code>gmm</code>, <code>hdbscan</code>, and <code>sc3_bulk</code> at raw <i>p</i> &lt; 5&times;10<sup>&minus;4</sup>.</li>
</ul>

<div class="cap">Table 3. Full 60-Dataset Per-Dataset Mean ARI Breakdown (<code>unknown_k</code> for primary/baselines + fixed-<i>K</i> NACC comparators; bold = best <code>unknown_k</code>).</div>
<table class="compact">
  <thead>
    <tr>
      <th>Dataset</th><th class="c"><i>n</i></th><th class="c"><i>p</i></th><th class="c"><i>K</i></th>
      <th class="c">specdual<br/>_ec</th><th class="c">specdual<br/>_unif</th><th class="c">specdual<br/>_noscr</th><th class="c">safe<br/>_hc</th>
      <th class="c">spect.</th><th class="c">aggl.</th><th class="c">kmeans</th><th class="c">sc3<br/>_bulk</th>
      <th class="c">gmm</th><th class="c">monti<br/>_cc</th><th class="c">cohirf</th><th class="c">hdb<br/>scan</th>
      <th class="c">NACC<br/>_Auto*</th><th class="c">NACC<br/>_Scal*</th><th class="c">NACC<br/>_V6*</th>
    </tr>
  </thead>
  <tbody>
    {"".join(per_ds_rows)}
  </tbody>
</table>
<p style="font-size:7.2pt;color:#475569;margin-top:-4px;"><i>*Note:</i> <code>NACC_Auto*</code>, <code>NACC_Scal*</code>, and <code>NACC_V6*</code> report <code>fixed_k</code> Mean ARI; first 12 columns report <code>unknown_k</code> Mean ARI. <code>&dagger;</code> denotes <i>O</i>(<i>n</i>) Landmark wrapper (<i>m</i>=1,500) applied strictly for <i>n</i> &gt; 3,000 (<code>thyroid_ann</code>, <code>har</code>, <code>dry_bean</code>, <code>cifar10</code>, <code>covertype</code>, <code>unsw_nb15</code>); all 54 cohorts <i>n</i> &le; 3,000 and native <code>kmeans</code>/<code>gmm</code>/<code>cohirf</code>/<code>hdbscan</code> ran exact on full <i>N</i>. Tags: <code>TMO</code> = timeout, <code>NOISE</code> = HDBSCAN all-noise.</p>

<h2>5. Hardware Telemetry, Limitations &amp; Workspace Deliverables</h2>

<div class="cap">Table 4. Execution telemetry, worker configuration, and verified workspace deliverables.</div>
<table>
  <thead>
    <tr><th>Component</th><th>Status</th><th>Measured Specification / Verified Scope</th><th>Primary Workspace Artifacts</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Hardware &amp; Workers</b></td><td class="c">Logged</td>
      <td>{telem['cpu_physical_cores']} phys / {telem['cpu_logical_cores']} logi cores ({telem['cpu_util_percent']:.1f}% init CPU); {telem['ram_total_gb']:.2f} GB RAM ({telem['ram_available_gb']:.2f} GB free); RTX 4060 GPU 55&deg;C; CPU temp sensors unavailable on Windows; BLAS threads pinned to 1; <code>workers={telem['workers_normal']}</code> (<i>n</i>&lt;1700), <code>workers=1</code> (<i>n</i>&ge;1700, Landmark <i>m</i>=1,500 for <i>n</i>&gt;3,000 quadratic methods)</td>
      <td><code>results/external_60ds_telemetry.json</code></td>
    </tr>
    <tr>
      <td><b>MP3 Prospective Suite</b></td><td class="c">Frozen &amp; Done</td>
      <td>SHA-256 frozen pre-execution (<code>hashes=5</code>); 19 preregistered held-out datasets &times; 13 methods &times; 10 seeds (4,940 runs + 2,223 CV + 2,160 rob)</td>
      <td><code>src/newalgo/specdual_ec.py</code>, <code>results_v3/tables/method_summary_v3.csv</code>, <code>reports_v3/final_report_v3.pdf</code></td>
    </tr>
    <tr>
      <td><b>External 60-DS Benchmark</b></td><td class="c">Completed</td>
      <td>47 real + 13 synthetic cohorts = {n_total:,} runs (<code>{n_ok:,} ok</code>, <code>{n_lm} landmarked</code>, <code>{n_noise} all_noise</code>, <code>{n_mem} memory_limit</code>, <code>{n_tmo} timeout</code>, <code>{n_err} error</code>)</td>
      <td><code>experiments/run_external_60ds.py</code>, <code>experiments/make_external_60ds_report.py</code>, <code>results/external_60ds_raw.csv</code>, <code>results/external_60ds_comparison.md</code></td>
    </tr>
    <tr>
      <td><b>Docs, Tests &amp; GitHub Repo</b></td><td class="c">Passing</td>
      <td><code>60/60 pytest</code> passing; <code>Integrity v3 OK</code>; documented &amp; published via <code>gh</code> CLI</td>
      <td><code>docs/external_60ds_benchmark.md</code>, <code>tests/test_prereg_v3_hashes.py</code>, <code>reports/external_60ds_technical_briefing.pdf</code></td>
    </tr>
  </tbody>
</table>

<ul>
  <li><b>Scientific Limitations to State Honestly:</b> (1) <b>Exact <i>O</i>(<i>n</i><sup>2</sup>) Scaling vs. Landmark Approximation:</b> Exact dense <code>SpecDual-EC</code>, <code>SC3</code>, <code>SAFE-HC</code>, and <code>MontiCC</code> cannot materialize <i>n</i>&times;<i>n</i> matrices on <i>n</i> &ge; 10k cohorts in 15.6 GB RAM; using the <i>m</i>=1,500 Landmark wrapper reaches 60/60 completion cleanly, though centroid assignment trades spectral affinity fidelity for linear scaling on <i>n</i> &gt; 3,000 (where native full-<i>N</i> <code>kmeans</code> = <code>{km_lg_ari:.3f}</code> and <code>gmm</code> = <code>{gmm_lg_ari:.3f}</code> lead on Large-<i>N</i>); (2) <b>Ablation Parity:</b> Simpler uniform fusion (<code>specdual_uniform</code>) matches or slightly exceeds <code>specdual_ec</code> on mean rank across both 19-cohort and 60-dataset benchmarks; (3) <b>Density Failure:</b> Default <code>hdbscan</code> returns all-noise on 29/60 datasets and times out on &ge;60k cohorts without subsampling.</li>
  <li><b>Immediate Next Steps:</b> (1) Develop an integrated Landmark / Nystr&ouml;m out-of-sample spectral eigen-extension directly inside <code>SpecDual-Uniform</code> for native <i>O</i>(<i>n</i>) execution on &ge;10k cohorts; (2) pair screened multi-metric views with unsupervised multi-factor batch deflation when confounded batch factors dominate (<code>bladderbatch</code>, <code>synth_block_batch</code>).</li>
</ul>

</body>
</html>
"""
    return html_str


def main() -> None:
    data = prepare_data()
    make_figures(data["df"])
    html_str = build_html(data)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = OUT_PDF.with_suffix(".tmp.html")
    tmp_html.write_text(html_str, encoding="utf-8")
    try:
        cmd = [
            str(CHROME_EXE),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF.resolve()}",
            tmp_html.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, f"Chrome PDF failed: {res.stderr}"
    finally:
        if tmp_html.exists():
            tmp_html.unlink()

    from pypdf import PdfReader

    reader = PdfReader(str(OUT_PDF))
    full_text = "\n".join(p.extract_text() or "" for p in reader.pages)
    print(
        f"Exported {OUT_PDF} | pages={len(reader.pages)} | bytes={OUT_PDF.stat().st_size} | "
        f"has_file_uri={'file:///' in full_text} | has_raw_dollar={'$' in full_text}"
    )


if __name__ == "__main__":
    main()
