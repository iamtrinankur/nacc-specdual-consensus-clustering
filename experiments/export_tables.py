"""Export formatted summary tables to results/tables/ for Phase 5/6/9 reports."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    agg_dir = ROOT / "results" / "aggregated"
    tab_dir = ROOT / "results" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(agg_dir / "benchmark_summary.csv")
    ranks = pd.read_csv(agg_dir / "method_ranks.csv")
    stats = pd.read_csv(agg_dir / "statistical_tests.csv")
    abl = pd.read_csv(agg_dir / "ablation_summary.csv")
    auc = pd.read_csv(agg_dir / "robustness_auc.csv")

    ranks.to_csv(tab_dir / "overall_method_ranks.csv", index=False)
    stats.to_csv(tab_dir / "wilcoxon_holm_tests.csv", index=False)

    # Mean ± std ARI pivot table (datasets x methods)
    summary["ari_fmt"] = summary.apply(lambda r: f"{r['ari_mean']:.3f} ± {r['ari_std']:.3f}", axis=1)
    piv_ari = summary.pivot(index="method", columns="dataset", values="ari_fmt")
    piv_ari.to_csv(tab_dir / "ari_by_dataset_mean_std.csv")

    summary["nmi_fmt"] = summary.apply(lambda r: f"{r['nmi_mean']:.3f} ± {r['nmi_std']:.3f}", axis=1)
    piv_nmi = summary.pivot(index="method", columns="dataset", values="nmi_fmt")
    piv_nmi.to_csv(tab_dir / "nmi_by_dataset_mean_std.csv")

    # Ablation aggregate across datasets
    abl_order = ["NACC_V1", "NACC_V2", "NACC_V3_hybrid", "NACC_V4_hybrid", "NACC_V5_hybrid", "NACC_V6_hybrid"]
    abl_agg = (
        abl.groupby("method", as_index=False)[[
            "ari_mean", "nmi_mean", "silhouette_mean", "dunn_mean",
            "mean_stability_mean", "core_frac_mean", "halo_frac_mean", "uncertain_frac_mean",
            "weighted_features_rf_acc_mean", "cluster_augmented_rf_acc_mean", "runtime_sec_mean"
        ]]
        .mean()
    )
    abl_agg["method"] = pd.Categorical(abl_agg["method"], categories=abl_order, ordered=True)
    abl_agg = abl_agg.sort_values("method")
    abl_agg.to_csv(tab_dir / "ablation_overall.csv", index=False)

    # Robustness AUC pivot (method x perturbation)
    auc_piv = auc.groupby(["method", "perturbation"], as_index=False)["auc_ari"].mean().pivot(
        index="method", columns="perturbation", values="auc_ari"
    )
    auc_piv["mean_all_perts"] = auc_piv.mean(axis=1)
    auc_piv.sort_values("mean_all_perts", ascending=False).to_csv(tab_dir / "robustness_auc_summary.csv")
    print("[Tables] Exported formatted tables to", tab_dir, flush=True)


if __name__ == "__main__":
    main()
