"""Phase 5/6 statistical testing, aggregation tables, and publication figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parent.parent


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size in [-1, 1] for paired/unpaired arrays."""
    diffs = x[:, None] - y[None, :]
    gt = np.sum(diffs > 0)
    lt = np.sum(diffs < 0)
    return float((gt - lt) / max(1, x.size * y.size))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def compute_statistics(runs: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> Dict[str, object]:
    # Pivot mean ARI & NMI by dataset x method
    piv_ari = summary.pivot(index="dataset", columns="method", values="ari_mean")
    piv_nmi = summary.pivot(index="dataset", columns="method", values="nmi_mean")
    piv_sil = summary.pivot(index="dataset", columns="method", values="silhouette_mean")

    ranks_ari = piv_ari.rank(axis=1, ascending=False).mean(axis=0).sort_values()
    ranks_nmi = piv_nmi.rank(axis=1, ascending=False).mean(axis=0).sort_values()

    stat_ari, p_fried_ari = friedmanchisquare(*[piv_ari[c].values for c in piv_ari.columns])
    stat_nmi, p_fried_nmi = friedmanchisquare(*[piv_nmi[c].values for c in piv_nmi.columns])
    stat_sil, p_fried_sil = friedmanchisquare(*[piv_sil[c].values for c in piv_sil.columns])

    # Rank table
    rank_df = pd.DataFrame({
        "method": ranks_ari.index,
        "mean_ari": [float(piv_ari[m].mean()) for m in ranks_ari.index],
        "mean_nmi": [float(piv_nmi[m].mean()) for m in ranks_ari.index],
        "mean_sil": [float(piv_sil[m].mean()) for m in ranks_ari.index],
        "avg_rank_ari": ranks_ari.values,
        "avg_rank_nmi": [float(ranks_nmi[m]) for m in ranks_ari.index],
    })
    rank_df.to_csv(out_dir / "method_ranks.csv", index=False)

    # Pairwise Wilcoxon on all 80 dataset-seed runs: NACC_V6_hybrid vs every other method
    ref_method = "NACC_V6_hybrid"
    ref_runs = runs[runs["method"] == ref_method].sort_values(["dataset", "seed"])
    comp_rows = []
    p_ari_list, p_nmi_list = [], []

    for m in sorted(runs["method"].unique()):
        if m == ref_method:
            continue
        other = runs[runs["method"] == m].sort_values(["dataset", "seed"])
        x_ari = ref_runs["ari"].to_numpy()
        y_ari = other["ari"].to_numpy()
        x_nmi = ref_runs["nmi"].to_numpy()
        y_nmi = other["nmi"].to_numpy()

        try:
            _, p_a = wilcoxon(x_ari, y_ari) if not np.allclose(x_ari, y_ari) else (0.0, 1.0)
        except Exception:
            p_a = 1.0
        try:
            _, p_n = wilcoxon(x_nmi, y_nmi) if not np.allclose(x_nmi, y_nmi) else (0.0, 1.0)
        except Exception:
            p_n = 1.0

        p_ari_list.append(float(p_a))
        p_nmi_list.append(float(p_n))
        comp_rows.append({
            "comparator": m,
            "delta_ari_mean": float(np.mean(x_ari - y_ari)),
            "delta_nmi_mean": float(np.mean(x_nmi - y_nmi)),
            "cliffs_delta_ari": cliffs_delta(x_ari, y_ari),
            "cliffs_delta_nmi": cliffs_delta(x_nmi, y_nmi),
            "p_raw_ari": float(p_a),
            "p_raw_nmi": float(p_n),
        })

    adj_ari = holm_bonferroni(p_ari_list)
    adj_nmi = holm_bonferroni(p_nmi_list)
    for row, pa, pn in zip(comp_rows, adj_ari, adj_nmi):
        row["p_holm_ari"] = pa
        row["p_holm_nmi"] = pn

    stat_df = pd.DataFrame(comp_rows).sort_values("delta_ari_mean", ascending=False)
    stat_df.to_csv(out_dir / "statistical_tests.csv", index=False)

    # Ablation summary table
    abl_methods = [
        "NACC_V1", "NACC_V2", "NACC_V3_hybrid", "NACC_V4_hybrid", "NACC_V5_hybrid", "NACC_V6_hybrid"
    ]
    abl_df = summary[summary["method"].isin(abl_methods)].copy()
    abl_df.to_csv(out_dir / "ablation_summary.csv", index=False)

    return {
        "friedman_ari": {"stat": float(stat_ari), "p": float(p_fried_ari)},
        "friedman_nmi": {"stat": float(stat_nmi), "p": float(p_fried_nmi)},
        "friedman_sil": {"stat": float(stat_sil), "p": float(p_fried_sil)},
    }


def compute_robustness_auc(rob_agg: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    records = []
    for (ds, pert, fam, method), grp in rob_agg.groupby(["dataset", "perturbation", "family", "method"]):
        g = grp.sort_values("level")
        lvls = g["level"].to_numpy()
        span = max(float(lvls[-1] - lvls[0]), 1e-8)
        auc_ari = float(np.trapezoid(g["ari_mean"].to_numpy(), lvls) / span)
        auc_nmi = float(np.trapezoid(g["nmi_mean"].to_numpy(), lvls) / span)
        records.append({
            "dataset": ds,
            "perturbation": pert,
            "family": fam,
            "method": method,
            "auc_ari": auc_ari,
            "auc_nmi": auc_nmi,
        })
    auc_df = pd.DataFrame(records)
    auc_df.to_csv(out_dir / "robustness_auc.csv", index=False)
    return auc_df


def make_figures(
    summary: pd.DataFrame,
    rank_df: pd.DataFrame,
    rob_agg: pd.DataFrame,
    fp_data: dict,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

    # Fig 1: Mean ARI & NMI across 8 datasets for all 23 methods
    r_sorted = rank_df.sort_values("mean_ari", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    y_pos = np.arange(len(r_sorted))
    colors = ["#1f77b4" if "NACC_V6" in m else ("#ff7f0e" if m.startswith("NACC_") else ("#2ca02c" if m.startswith("Lit_") else "#7f7f7f")) for m in r_sorted["method"]]
    ax.barh(y_pos - 0.18, r_sorted["mean_ari"], height=0.35, color=colors, alpha=0.9, label="Mean ARI")
    ax.barh(y_pos + 0.18, r_sorted["mean_nmi"], height=0.35, color=colors, alpha=0.45, hatch="//", label="Mean NMI")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(r_sorted["method"])
    ax.set_xlabel("Score averaged across 8 datasets x 10 seeds")
    ax.set_title("Overall Clustering Quality (ARI & NMI) Across 23 Methods")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_method_ranks_ari_nmi.png")
    plt.close(fig)

    # Fig 2: Ablation progression V1 -> V6 across datasets
    abl_order = ["NACC_V1", "NACC_V2", "NACC_V3_hybrid", "NACC_V4_hybrid", "NACC_V5_hybrid", "NACC_V6_hybrid"]
    abl = summary[summary["method"].isin(abl_order)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ds, grp in abl.groupby("dataset"):
        g = grp.set_index("method").reindex(abl_order)
        axes[0].plot(range(len(abl_order)), g["ari_mean"], marker="o", label=ds)
        axes[1].plot(range(len(abl_order)), g["nmi_mean"], marker="s", label=ds)
    for ax, ttl in zip(axes, ["Ablation ARI (V1 -> V6)", "Ablation NMI (V1 -> V6)"]):
        ax.set_xticks(range(len(abl_order)))
        ax.set_xticklabels(["V1", "V2", "V3", "V4", "V5", "V6"])
        ax.set_title(ttl)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean Score (10 seeds)")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_ablation_progression.png")
    plt.close(fig)

    # Fig 3: 6-panel Noise-Response Curves (averaged across datasets)
    perts = ["additive_noise", "feature_dropout", "sample_resampling", "outliers", "distribution_shift", "batch_effect"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    overall_rob = rob_agg.groupby(["perturbation", "level", "method"], as_index=False)["ari_mean"].mean()
    for ax, ptype in zip(axes.flat, perts):
        sub = overall_rob[overall_rob["perturbation"] == ptype]
        for m, mg in sub.groupby("method"):
            mg = mg.sort_values("level")
            lw = 2.4 if m == "NACC_V6_hybrid" else 1.3
            ls = "-" if "NACC" in m or "Lit" in m else "--"
            ax.plot(mg["level"], mg["ari_mean"], marker="o", markersize=3.5, linewidth=lw, linestyle=ls, label=m)
        ax.set_title(ptype.replace("_", " ").title())
        ax.grid(alpha=0.3)
    axes[1, 1].set_xlabel("Perturbation Severity Level")
    axes[0, 0].set_ylabel("Mean ARI")
    axes[1, 0].set_ylabel("Mean ARI")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(fig_dir / "fig3_robustness_curves.png")
    plt.close(fig)

    # Fig 4: Cluster Reliability Fingerprints (synth_hetero_reliability, srbct, lung)
    show_ds = [d for d in ["synth_hetero_reliability", "srbct", "lung"] if d in fp_data]
    if show_ds:
        fig, axes = plt.subplots(1, len(show_ds), figsize=(4.2 * len(show_ds), 3.8))
        if len(show_ds) == 1:
            axes = [axes]
        axes_names = ["additive_noise", "feature_dropout", "sample_resampling", "distribution_shift", "batch_effect"]
        short_ax = ["Noise", "Dropout", "Sample", "Shift", "Batch"]
        for ax, ds in zip(axes, show_ds):
            cfp = fp_data[ds]["cluster_fingerprint"]["cluster_fingerprints"]
            cids = sorted(cfp.keys(), key=int)
            mat = np.array([[cfp[c][a] for a in axes_names] for c in cids])
            im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(range(len(short_ax)))
            ax.set_xticklabels(short_ax, rotation=30, ha="right")
            ax.set_yticks(range(len(cids)))
            ax.set_yticklabels([f"C{c}" for c in cids])
            ax.set_title(f"{ds}\n(spread={fp_data[ds]['cluster_fingerprint']['reliability_heterogeneity_spread']:.2f})")
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black" if mat[i, j] < 0.65 else "white", fontsize=7.5)
        fig.colorbar(im, ax=axes, shrink=0.8, label="Mean Jaccard Retention")
        plt.savefig(fig_dir / "fig4_cluster_fingerprints.png", bbox_inches="tight")
        plt.close(fig)

    # Fig 5: Runtime vs Mean ARI Pareto
    rt = summary.groupby("method", as_index=False)[["ari_mean", "runtime_sec_mean"]].mean()
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for _, row in rt.iterrows():
        m = row["method"]
        col = "#1f77b4" if "NACC_V6" in m else ("#ff7f0e" if m.startswith("NACC_") else ("#2ca02c" if m.startswith("Lit_") else "#555555"))
        ax.scatter(row["runtime_sec_mean"], row["ari_mean"], color=col, s=55)
        ax.annotate(m, (row["runtime_sec_mean"], row["ari_mean"]), fontsize=6.8, xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Mean Runtime per Fit (seconds, log scale)")
    ax.set_ylabel("Mean ARI Across 8 Datasets")
    ax.set_title("Accuracy vs. Runtime Trade-off")
    ax.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_runtime_vs_ari.png")
    plt.close(fig)


def main() -> None:
    raw_dir = ROOT / "results" / "raw"
    agg_dir = ROOT / "results" / "aggregated"
    fig_dir = ROOT / "results" / "figures"

    runs = pd.read_csv(raw_dir / "benchmark_runs.csv")
    summary = pd.read_csv(agg_dir / "benchmark_summary.csv")
    rob_agg = pd.read_csv(agg_dir / "robustness_summary.csv")
    fp_data = json.loads((raw_dir / "cluster_fingerprints.json").read_text(encoding="utf-8"))

    friedman_res = compute_statistics(runs, summary, agg_dir)
    rank_df = pd.read_csv(agg_dir / "method_ranks.csv")
    compute_robustness_auc(rob_agg, agg_dir)
    make_figures(summary, rank_df, rob_agg, fp_data, fig_dir)
    (agg_dir / "friedman_summary.json").write_text(json.dumps(friedman_res, indent=2), encoding="utf-8")
    print("[Analysis] Generated statistical tables and 5 figures in results/figures/", flush=True)


if __name__ == "__main__":
    main()
