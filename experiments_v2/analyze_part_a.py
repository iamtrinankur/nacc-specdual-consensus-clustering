"""Part A statistical strengthening, component ablation, mixed-effects/blocked-bootstrap, power analysis, and figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, nct, norm, studentized_range, t as t_dist, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v2.loader_v2 import DEV_DATASETS, HELDOUT_DATASETS  # noqa: E402


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    diffs = x[:, None] - y[None, :]
    gt = np.sum(diffs > 0)
    lt = np.sum(diffs < 0)
    return float((gt - lt) / max(1, x.size * y.size))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def _safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or np.allclose(x, y):
        return 1.0
    try:
        return float(wilcoxon(x, y).pvalue)
    except Exception:
        return 1.0


def _paired_bootstrap_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(x)
    diff = x - y
    idx = rng.integers(0, n, size=(n_boot, n))
    d_boot = np.mean(diff[idx], axis=1)
    sd_boot = np.std(diff[idx], axis=1, ddof=1)
    dz_boot = np.where(sd_boot > 1e-12, d_boot / sd_boot, 0.0)

    # Dataset-level bootstrap for Cliff's delta
    cd_boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bi = idx[b]
        cd_boot[b] = cliffs_delta(x[bi], y[bi])

    sd_obs = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    dz_obs = float(np.mean(diff) / sd_obs) if sd_obs > 1e-12 else 0.0
    return {
        "delta_mean": float(np.mean(diff)),
        "delta_ci95_low": float(np.quantile(d_boot, 0.025)),
        "delta_ci95_high": float(np.quantile(d_boot, 0.975)),
        "cohens_dz": dz_obs,
        "dz_ci95_low": float(np.quantile(dz_boot, 0.025)),
        "dz_ci95_high": float(np.quantile(dz_boot, 0.975)),
        "cliffs_delta": cliffs_delta(x, y),
        "cd_ci95_low": float(np.quantile(cd_boot, 0.025)),
        "cd_ci95_high": float(np.quantile(cd_boot, 0.975)),
    }


def _blocked_bootstrap_and_random_effects(
    runs_df: pd.DataFrame, m_target: str, m_ref: str, datasets: List[str], n_boot: int = 2000, seed: int = 42
) -> Dict[str, Any]:
    """Random-intercept variance-components test + dataset-blocked bootstrap on paired run differences."""
    sub_t = runs_df[runs_df["method"] == m_target].set_index(["dataset", "seed"])["ari"]
    sub_r = runs_df[runs_df["method"] == m_ref].set_index(["dataset", "seed"])["ari"]
    common_idx = sub_t.index.intersection(sub_r.index)
    diff_s = (sub_t.loc[common_idx] - sub_r.loc[common_idx]).reset_index()
    diff_s.columns = ["dataset", "seed", "diff"]

    # Matrix (n_datasets x n_seeds)
    piv = diff_s.pivot(index="dataset", columns="seed", values="diff").loc[datasets]
    mat = piv.to_numpy(dtype=np.float64)
    n_ds, n_s = mat.shape
    ds_means = np.mean(mat, axis=1)
    grand_mean = float(np.mean(ds_means))

    # One-way random effects ANOVA decomposition: within-dataset vs between-dataset variance
    ss_within = float(np.sum((mat - ds_means[:, None]) ** 2))
    ms_within = ss_within / max(1, n_ds * (n_s - 1))
    ss_between = float(n_s * np.sum((ds_means - grand_mean) ** 2))
    ms_between = ss_between / max(1, n_ds - 1)
    sigma2_w = ms_within
    sigma2_b = max(0.0, (ms_between - ms_within) / max(1, n_s))
    icc = float(sigma2_b / (sigma2_b + sigma2_w)) if (sigma2_b + sigma2_w) > 1e-12 else 0.0

    # Random-effects SE of grand_mean equals sqrt(MS_between / (n_ds * n_s)) = std(ds_means, ddof=1) / sqrt(n_ds)
    re_se = float(np.sqrt(max(ms_between, ms_within) / (n_ds * n_s)))
    t_re = float(grand_mean / re_se) if re_se > 1e-12 else 0.0
    p_re = float(2.0 * t_dist.sf(abs(t_re), df=max(1, n_ds - 1)))

    # Two-stage blocked bootstrap (resample datasets, then resample seeds within dataset)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ds_pick = rng.integers(0, n_ds, size=n_ds)
        seed_pick = rng.integers(0, n_s, size=(n_ds, n_s))
        sample_vals = mat[ds_pick[:, None], seed_pick]
        boot_means[b] = float(np.mean(sample_vals))

    ci_lo, ci_hi = float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))
    # Two-sided bootstrap p-value via percentile inversion around 0
    p_boot = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    p_boot = min(1.0, max(p_boot, 1.0 / (n_boot + 1)))

    return {
        "re_mean_diff": grand_mean,
        "re_se": re_se,
        "re_t_stat": t_re,
        "re_p_value": p_re,
        "icc_dataset": icc,
        "sigma2_between": float(sigma2_b),
        "sigma2_within": float(sigma2_w),
        "blocked_boot_ci95_low": ci_lo,
        "blocked_boot_ci95_high": ci_hi,
        "blocked_boot_p": p_boot,
    }


def _power_n80(dz: float, alpha: float) -> int | None:
    """Minimum number of datasets n for 80% power in two-sided paired t-test given effect size dz."""
    abs_dz = abs(float(dz))
    if abs_dz < 1e-6:
        return None
    for n in range(4, 5000):
        df = n - 1
        crit = float(t_dist.ppf(1.0 - alpha / 2.0, df))
        ncp = abs_dz * np.sqrt(n)
        pwr = float(1.0 - nct.cdf(crit, df, ncp) + nct.cdf(-crit, df, ncp))
        if pwr >= 0.80:
            return int(n)
    return 5000


def analyze_split(
    split_name: str,
    runs_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    datasets: List[str],
    out_dir: Path,
) -> Dict[str, Any]:
    sub_runs = runs_df[runs_df["dataset"].isin(datasets)].copy()
    sub_sum = summary_df[summary_df["dataset"].isin(datasets)].copy()

    piv_ari = sub_sum.pivot(index="dataset", columns="method", values="ari_mean").loc[datasets]
    piv_nmi = sub_sum.pivot(index="dataset", columns="method", values="nmi_mean").loc[datasets]
    piv_sil = sub_sum.pivot(index="dataset", columns="method", values="silhouette_mean").loc[datasets]

    n_ds = len(datasets)
    k_methods = piv_ari.shape[1]

    ranks_ari = piv_ari.rank(axis=1, ascending=False).mean(axis=0).sort_values()
    ranks_nmi = piv_nmi.rank(axis=1, ascending=False).mean(axis=0).sort_values()

    stat_ari, p_fried_ari = friedmanchisquare(*[piv_ari[c].values for c in piv_ari.columns])
    stat_nmi, p_fried_nmi = friedmanchisquare(*[piv_nmi[c].values for c in piv_nmi.columns])
    stat_sil, p_fried_sil = friedmanchisquare(*[piv_sil[c].values for c in piv_sil.columns])

    q_alpha = float(studentized_range.ppf(0.95, k_methods, np.inf) / np.sqrt(2.0))
    nemenyi_cd = float(q_alpha * np.sqrt(k_methods * (k_methods + 1) / (6.0 * n_ds)))

    rank_df = pd.DataFrame({
        "split": split_name,
        "n_datasets": n_ds,
        "method": ranks_ari.index,
        "mean_ari": [float(piv_ari[m].mean()) for m in ranks_ari.index],
        "std_ari_across_ds": [float(piv_ari[m].std(ddof=1)) for m in ranks_ari.index],
        "mean_nmi": [float(piv_nmi[m].mean()) for m in ranks_ari.index],
        "mean_sil": [float(piv_sil[m].mean()) for m in ranks_ari.index],
        "avg_rank_ari": ranks_ari.values,
        "avg_rank_nmi": [float(ranks_nmi[m]) for m in ranks_ari.index],
        "nemenyi_cd_05": nemenyi_cd,
    })
    rank_df.to_csv(out_dir / f"{split_name}_method_ranks.csv", index=False)

    # All unique pairwise tests:
    # 1) NACC_V6_hybrid vs all 22 other methods (22 tests)
    # 2) Component ablation step comparisons not already in (1) (6 tests):
    #    V2 vs V1, V3_hybrid vs V2, V4_hybrid vs V3_hybrid, V5_hybrid vs V3_hybrid,
    #    V6_hybrid vs V3_hybrid (already in 1), V6_hybrid vs V4_hybrid (already in 1), V6_hybrid vs V5_hybrid (already in 1)
    #    V6_ga vs V3_hybrid, V6_pso vs V3_hybrid -> keep clean 5 non-overlapping step pairs!
    ref_method = "NACC_V6_hybrid"
    test_specs: List[Tuple[str, str, str]] = []
    for m in sorted(piv_ari.columns):
        if m != ref_method:
            test_specs.append(("vs_v6_hybrid", ref_method, m))

    step_pairs = [
        ("ablation_step", "NACC_V2", "NACC_V1"),
        ("ablation_step", "NACC_V3_hybrid", "NACC_V2"),
        ("ablation_step", "NACC_V4_hybrid", "NACC_V3_hybrid"),
        ("ablation_step", "NACC_V5_hybrid", "NACC_V3_hybrid"),
        ("ablation_step", "NACC_V3_hybrid", "NACC_V6_filter"),
    ]
    test_specs.extend(step_pairs)

    rows = []
    p_ds_ari_list, p_ds_nmi_list, p_run_ari_list = [], [], []
    ref_runs_all = sub_runs.sort_values(["dataset", "seed"])

    for t_idx, (family_tag, m_a, m_b) in enumerate(test_specs):
        xa = piv_ari[m_a].to_numpy(dtype=np.float64)
        xb = piv_ari[m_b].to_numpy(dtype=np.float64)
        na = piv_nmi[m_a].to_numpy(dtype=np.float64)
        nb = piv_nmi[m_b].to_numpy(dtype=np.float64)

        p_ds_ari = _safe_wilcoxon(xa, xb)
        p_ds_nmi = _safe_wilcoxon(na, nb)
        boot_stats = _paired_bootstrap_ci(xa, xb, n_boot=2000, seed=1000 + t_idx)
        re_stats = _blocked_bootstrap_and_random_effects(sub_runs, m_a, m_b, datasets, n_boot=2000, seed=2000 + t_idx)

        # Secondary run-level (non-independent) Wilcoxon
        ra = ref_runs_all[ref_runs_all["method"] == m_a]["ari"].to_numpy()
        rb = ref_runs_all[ref_runs_all["method"] == m_b]["ari"].to_numpy()
        p_run_ari = _safe_wilcoxon(ra, rb)

        # Wins / ties / losses across datasets
        wins = int(np.sum(xa > xb + 1e-12))
        ties = int(np.sum(np.abs(xa - xb) <= 1e-12))
        losses = int(np.sum(xa < xb - 1e-12))

        p_ds_ari_list.append(p_ds_ari)
        p_ds_nmi_list.append(p_ds_nmi)
        p_run_ari_list.append(p_run_ari)

        n80_uncorr = _power_n80(boot_stats["cohens_dz"], alpha=0.05)
        n80_bonf22 = _power_n80(boot_stats["cohens_dz"], alpha=0.05 / 22.0)

        rows.append({
            "split": split_name,
            "n_datasets": n_ds,
            "n_runs": len(ra),
            "test_family": family_tag,
            "method_a": m_a,
            "method_b": m_b,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "mean_ari_a": float(np.mean(xa)),
            "mean_ari_b": float(np.mean(xb)),
            "p_raw_ds_ari": p_ds_ari,
            "p_raw_ds_nmi": p_ds_nmi,
            "p_raw_run_ari": p_run_ari,
            "n80_alpha05": n80_uncorr if n80_uncorr is not None else np.nan,
            "n80_alpha_bonf22": n80_bonf22 if n80_bonf22 is not None else np.nan,
            **boot_stats,
            **re_stats,
        })

    # Holm correction across ALL m = len(test_specs) = 27 tests in this split
    p_holm_all = holm_bonferroni(p_ds_ari_list)
    p_holm_nmi_all = holm_bonferroni(p_ds_nmi_list)
    p_holm_run_all = holm_bonferroni(p_run_ari_list)
    # Also report Holm within the 22 pairwise comparisons vs V6_hybrid for direct comparison with Master Prompt 1
    p_holm_22 = holm_bonferroni(p_ds_ari_list[:22]) + [np.nan] * (len(test_specs) - 22)

    for i, r in enumerate(rows):
        r["p_holm_all_ds_ari"] = p_holm_all[i]
        r["p_holm_22_ds_ari"] = p_holm_22[i]
        r["p_holm_all_ds_nmi"] = p_holm_nmi_all[i]
        r["p_holm_all_run_ari"] = p_holm_run_all[i]
        r["n_tests_holm_all"] = len(test_specs)

    stat_df = pd.DataFrame(rows)
    stat_df.to_csv(out_dir / f"{split_name}_statistical_tests.csv", index=False)

    # Nemenyi significant pairs vs NACC_V6_hybrid
    v6_rank = float(ranks_ari[ref_method])
    nemenyi_sig = [
        m for m, rk in ranks_ari.items() if m != ref_method and abs(float(rk) - v6_rank) > nemenyi_cd
    ]

    return {
        "split": split_name,
        "n_datasets": n_ds,
        "k_methods": int(k_methods),
        "n_tests_holm": len(test_specs),
        "friedman_ari": {"stat": float(stat_ari), "p": float(p_fried_ari)},
        "friedman_nmi": {"stat": float(stat_nmi), "p": float(p_fried_nmi)},
        "friedman_sil": {"stat": float(stat_sil), "p": float(p_fried_sil)},
        "nemenyi_cd_05": nemenyi_cd,
        "v6_hybrid_avg_rank_ari": v6_rank,
        "nemenyi_sig_worse_than_v6_hybrid": nemenyi_sig,
    }


def make_part_a_figures(
    comb_sum: pd.DataFrame,
    held_ranks: pd.DataFrame,
    comb_ranks: pd.DataFrame,
    held_rob_agg: pd.DataFrame,
    nemenyi_cd_comb: float,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

    # Fig A1: Held-out (n=15) vs Combined (n=23) mean ARI across 23 methods
    m_order = comb_ranks.sort_values("mean_ari", ascending=True)["method"].tolist()
    h_map = held_ranks.set_index("method")["mean_ari"].to_dict()
    c_map = comb_ranks.set_index("method")["mean_ari"].to_dict()
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    y_pos = np.arange(len(m_order))
    ax.barh(y_pos - 0.18, [h_map[m] for m in m_order], height=0.35, color="#2b6cb0", alpha=0.88, label="Held-Out (n=15)")
    ax.barh(y_pos + 0.18, [c_map[m] for m in m_order], height=0.35, color="#dd6b20", alpha=0.85, label="Combined (n=23)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_order)
    ax.set_xlabel("Mean ARI Across Datasets (10 seeds each)")
    ax.set_title("Frozen 23-Method Comparison: Held-Out (n=15) vs. Combined (n=23)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_a1_heldout_combined_ranks.png")
    plt.close(fig)

    # Fig A2: Component ablation progression on Dev (n=8), Held-Out (n=15), Combined (n=23)
    abl_order = ["NACC_V1", "NACC_V2", "NACC_V3_hybrid", "NACC_V4_hybrid", "NACC_V5_hybrid", "NACC_V6_hybrid"]
    labels_short = ["V1\n(KMeans)", "V2\n(+Base)", "V3\n(+GA/PSO)", "V4\n(+Rm)", "V5\n(+wm,DH)", "V6\n(Full)"]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for split_lbl, col_hex in [("dev", "#718096"), ("heldout", "#2b6cb0"), ("combined", "#c53030")]:
        sub = comb_sum if split_lbl == "combined" else comb_sum[comb_sum["split"] == split_lbl]
        means = [float(sub[sub["method"] == m]["ari_mean"].mean()) for m in abl_order]
        ses = [float(sub[sub["method"] == m]["ari_mean"].std(ddof=1) / np.sqrt(sub[sub["method"] == m]["dataset"].nunique())) for m in abl_order]
        ax.errorbar(range(len(abl_order)), means, yerr=ses, marker="o", capsize=4, linewidth=2.0, label=f"{split_lbl} (mean ± SE)", color=col_hex)
    ax.set_xticks(range(len(abl_order)))
    ax.set_xticklabels(labels_short)
    ax.set_ylabel("Mean ARI Across Datasets")
    ax.set_title("Component-Level Ablation Progression (V1 → V6)")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_a2_ablation_combined.png")
    plt.close(fig)

    # Fig A3: Average Rank + Nemenyi Critical Difference band (Combined n=23)
    rc = comb_ranks.sort_values("avg_rank_ari", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    y_pos = np.arange(len(rc))
    v6_rk = float(rc.loc[rc["method"] == "NACC_V6_hybrid", "avg_rank_ari"].iloc[0])
    colors = ["#2b6cb0" if rk <= v6_rk + nemenyi_cd_comb else "#a0aec0" for rk in rc["avg_rank_ari"]]
    ax.barh(y_pos, rc["avg_rank_ari"], color=colors, height=0.62)
    ax.axvline(v6_rk + nemenyi_cd_comb, color="#c53030", linestyle="--", linewidth=1.6, label=f"NACC_V6_hybrid + CD ({v6_rk + nemenyi_cd_comb:.2f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rc["method"])
    ax.invert_yaxis()
    ax.set_xlabel("Average ARI Rank (lower is better; n=23 datasets)")
    ax.set_title(f"Combined Average Rank & Nemenyi CD (CD = {nemenyi_cd_comb:.2f} at α=0.05)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_a3_nemenyi_cd_combined.png")
    plt.close(fig)

    # Fig A4: Held-out 6-panel robustness curves
    perts = ["additive_noise", "feature_dropout", "sample_resampling", "outliers", "distribution_shift", "batch_effect"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    overall_rob = held_rob_agg.groupby(["perturbation", "level", "method"], as_index=False)["ari_mean"].mean()
    for ax, ptype in zip(axes.flat, perts):
        sub = overall_rob[overall_rob["perturbation"] == ptype]
        for m, mg in sub.groupby("method"):
            mg = mg.sort_values("level")
            lw = 2.4 if m == "NACC_V6_hybrid" else 1.2
            ls = "-" if "NACC" in m or "Lit" in m else "--"
            ax.plot(mg["level"], mg["ari_mean"], marker="o", markersize=3.5, linewidth=lw, linestyle=ls, label=m)
        ax.set_title(ptype.replace("_", " ").title())
        ax.grid(alpha=0.3)
    axes[1, 1].set_xlabel("Perturbation Severity Level")
    axes[0, 0].set_ylabel("Mean ARI (Held-Out Subset)")
    axes[1, 0].set_ylabel("Mean ARI (Held-Out Subset)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(fig_dir / "fig_a4_heldout_robustness_curves.png")
    plt.close(fig)


def main() -> None:
    agg_dir = ROOT / "results_v2" / "aggregated"
    fig_dir = ROOT / "results_v2" / "figures"
    agg_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dev_runs = pd.read_csv(ROOT / "results" / "raw" / "benchmark_runs.csv")
    dev_runs["split"] = "dev"
    dev_sum = pd.read_csv(ROOT / "results" / "aggregated" / "benchmark_summary.csv")
    dev_sum["split"] = "dev"

    held_runs = pd.read_csv(ROOT / "results_v2" / "raw" / "heldout_benchmark_runs.csv")
    held_sum = pd.read_csv(ROOT / "results_v2" / "aggregated" / "heldout_benchmark_summary.csv")

    comb_runs = pd.concat([dev_runs, held_runs], ignore_index=True)
    comb_sum = pd.concat([dev_sum, held_sum], ignore_index=True)
    comb_runs.to_csv(ROOT / "results_v2" / "raw" / "combined_benchmark_runs.csv", index=False)
    comb_sum.to_csv(agg_dir / "combined_benchmark_summary.csv", index=False)

    dev_res = analyze_split("dev", dev_runs, dev_sum, DEV_DATASETS, agg_dir)
    held_res = analyze_split("heldout", held_runs, held_sum, HELDOUT_DATASETS, agg_dir)
    comb_res = analyze_split("combined", comb_runs, comb_sum, DEV_DATASETS + HELDOUT_DATASETS, agg_dir)

    # Cross-split global Holm correction across all 54 new hypothesis tests (27 heldout + 27 combined)
    h_df = pd.read_csv(agg_dir / "heldout_statistical_tests.csv")
    c_df = pd.read_csv(agg_dir / "combined_statistical_tests.csv")
    all_p = h_df["p_raw_ds_ari"].tolist() + c_df["p_raw_ds_ari"].tolist()
    all_holm = holm_bonferroni(all_p)
    h_df["p_holm_global54"] = all_holm[: len(h_df)]
    c_df["p_holm_global54"] = all_holm[len(h_df) :]
    h_df.to_csv(agg_dir / "heldout_statistical_tests.csv", index=False)
    c_df.to_csv(agg_dir / "combined_statistical_tests.csv", index=False)

    # Robustness AUC on held-out subset
    held_rob_agg = pd.read_csv(agg_dir / "heldout_robustness_summary.csv")
    rob_records = []
    for (ds, pert, fam, method), grp in held_rob_agg.groupby(["dataset", "perturbation", "family", "method"]):
        g = grp.sort_values("level")
        lvls = g["level"].to_numpy()
        span = max(float(lvls[-1] - lvls[0]), 1e-8)
        rob_records.append({
            "dataset": ds,
            "perturbation": pert,
            "family": fam,
            "method": method,
            "auc_ari": float(np.trapezoid(g["ari_mean"].to_numpy(), lvls) / span),
            "auc_nmi": float(np.trapezoid(g["nmi_mean"].to_numpy(), lvls) / span),
        })
    pd.DataFrame(rob_records).to_csv(agg_dir / "heldout_robustness_auc.csv", index=False)

    held_ranks = pd.read_csv(agg_dir / "heldout_method_ranks.csv")
    comb_ranks = pd.read_csv(agg_dir / "combined_method_ranks.csv")
    make_part_a_figures(comb_sum, held_ranks, comb_ranks, held_rob_agg, comb_res["nemenyi_cd_05"], fig_dir)

    summary_json = {
        "dev": dev_res,
        "heldout": held_res,
        "combined": comb_res,
    }
    (agg_dir / "part_a_friedman_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print("[Part A Analysis] Complete -> results_v2/aggregated/part_a_friedman_summary.json", flush=True)


if __name__ == "__main__":
    main()
