"""Phase 6 & 7 Quantitative Pipeline: Prospective Held-Out Evaluation & Statistical Suite.

Runs the frozen SpecDualEC method, its 3 frozen ablations, and all 9 Phase 1 baselines
across the 19 brand-new preregistered held-out datasets under BOTH Oracle K and Estimated K,
plus downstream 5-fold CV classifier validation, held-out perturbation curves, dataset
properties, Friedman/Nemenyi/Holm-Wilcoxon tests, blocked bootstrap, power analysis, and figures.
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
import math
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kurtosis, nct, norm, studentized_range, t as t_dist, wilcoxon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v3.loader_v3 import HELDOUT_V3_DATASETS, load_dataset_v3  # noqa: E402
from src.extensions_v2.auto_nacc import diagnose_data_regime  # noqa: E402
from src.improvements.pareto_feature_opt import compute_winsor_bc_gates  # noqa: E402
from src.newalgo.baselines_v3 import V3_BASELINE_NAMES, build_v3_baselines  # noqa: E402
from src.newalgo.specdual_ec import V3_NEWALGO_NAMES, build_v3_newalgo_suite  # noqa: E402
from src.utils import compute_external_metrics, compute_internal_metrics  # noqa: E402


ALL_V3_METHODS: List[str] = V3_NEWALGO_NAMES + V3_BASELINE_NAMES
ROBUST_SUBSET_V3: List[str] = [
    "lymphoma9",
    "chemo_taxane",
    "mice_protein",
    "ap_colon_lung",
    "synth_v3_heavytail",
    "synth_v3_sparse",
]


def _build_all_13_methods() -> Dict[str, Any]:
    # Frozen preregistered defaults (Config C4)
    methods = build_v3_newalgo_suite()
    methods.update(build_v3_baselines())
    return methods


def _run_one_heldout_seed(ds_name: str, seed: int, k_mode: str) -> List[Dict[str, Any]]:
    X, y = load_dataset_v3(ds_name, standardize=True)
    k_true = int(len(np.unique(y)))
    n_arg = k_true if k_mode == "oracle" else None
    models = _build_all_13_methods()
    rows: List[Dict[str, Any]] = []

    for mname in ALL_V3_METHODS:
        m = models[mname]
        if seed == 42:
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
        k_found = int(len(np.unique(lbl)))
        rows.append({
            "dataset": ds_name,
            "seed": seed,
            "k_mode": k_mode,
            "method": mname,
            "k_true": k_true,
            "k_found": k_found,
            "k_abs_err": int(abs(k_found - k_true)),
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


def _run_one_downstream(ds_name: str, seed: int) -> List[Dict[str, Any]]:
    """5-fold CV classifier consistency & OOF generalization of discovered clusters (KNN, RF, LinearSVM)."""
    X, y_true = load_dataset_v3(ds_name, standardize=True)
    n, p = X.shape
    k_true = int(len(np.unique(y_true)))
    if p > 128:
        X_feat = PCA(n_components=min(64, n - 1, p), random_state=42).fit_transform(X)
    else:
        X_feat = X

    models = _build_all_13_methods()
    rows: List[Dict[str, Any]] = []
    for mname in ALL_V3_METHODS:
        lbl = models[mname].fit(X, n_clusters=k_true, seed=seed).predict_labels()
        uniq, cnts = np.unique(lbl, return_counts=True)
        if len(uniq) < 2:
            for clf_name in ("knn5", "rf50", "linsvm"):
                rows.append({
                    "dataset": ds_name, "seed": seed, "method": mname, "classifier": clf_name,
                    "cv_cluster_acc": 1.0 if len(uniq) == 1 else 0.0,
                    "cv_cluster_f1": 0.0, "oof_true_ari": 0.0,
                })
            continue

        n_splits = min(5, max(2, int(cnts.min())))
        if int(cnts.min()) >= n_splits:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            split_iter = splitter.split(X_feat, lbl)
        else:
            splitter = KFold(n_splits=min(5, n), shuffle=True, random_state=seed)
            split_iter = splitter.split(X_feat)
        splits = list(split_iter)

        clfs = {
            "knn5": lambda: KNeighborsClassifier(n_neighbors=min(5, max(1, n // 10))),
            "rf50": lambda: RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1),
            "linsvm": lambda: LinearSVC(random_state=seed, max_iter=2000, dual="auto"),
        }
        for cname, cfn in clfs.items():
            oof_pred = np.zeros(n, dtype=int)
            for tr, te in splits:
                y_tr = lbl[tr]
                if len(np.unique(y_tr)) < 2:
                    oof_pred[te] = int(y_tr[0])
                else:
                    clf = cfn()
                    clf.fit(X_feat[tr], y_tr)
                    oof_pred[te] = clf.predict(X_feat[te])
            rows.append({
                "dataset": ds_name,
                "seed": seed,
                "method": mname,
                "classifier": cname,
                "cv_cluster_acc": float(accuracy_score(lbl, oof_pred)),
                "cv_cluster_f1": float(f1_score(lbl, oof_pred, average="macro", zero_division=0)),
                "oof_true_ari": float(adjusted_rand_score(y_true, oof_pred)),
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
        Xp[rng.random(size=X.shape) < (0.45 * level)] = 0.0
    elif ptype == "norm_scale":
        Xp = Xp * np.exp(rng.normal(0.0, 0.9 * level, size=(n, 1)))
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


def _run_one_perturb_v3(ds_name: str, ptype: str, level: float, seed: int) -> List[Dict[str, Any]]:
    X, y = load_dataset_v3(ds_name, standardize=True)
    k_true = int(len(np.unique(y)))
    Xp = _apply_perturbation(X, ptype, level, seed=2000 + seed * 19)
    models_all = _build_all_13_methods()
    sel = ["specdual_ec", "sc3_bulk", "safe_hc", "spectral", "kmeans"]
    rows: List[Dict[str, Any]] = []
    for mname in sel:
        lbl = models_all[mname].fit(Xp, n_clusters=k_true, seed=seed).predict_labels()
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


def _compute_heldout_properties(ds_name: str) -> Dict[str, Any]:
    X, y = load_dataset_v3(ds_name, standardize=True)
    n, p = X.shape
    k = int(len(np.unique(y)))
    _, cnts = np.unique(y, return_counts=True)
    imbalance = float(cnts.max() / max(1, cnts.min()))
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    eigs = s ** 2
    e_var = eigs / max(float(np.sum(eigs)), 1e-12)
    top_k_var = float(np.sum(e_var[:k]))
    med_eig = float(np.median(eigs)) if len(eigs) > 0 else 1.0
    snr_eig_ratio = float(np.mean(eigs[:k]) / max(med_eig, 1e-12))
    kurt_vals = kurtosis(X, axis=0, fisher=True, nan_policy="omit")
    kurt_q95 = float(np.nanquantile(kurt_vals, 0.95))
    _, out_d = diagnose_data_regime(X, n_clusters=k, seed=42)
    batch_d = out_d.get("batch_info", {})
    s_norms = np.linalg.norm(X, axis=1)
    norm_cv = float(np.std(s_norms) / max(float(np.mean(s_norms)), 1e-12))
    Zp = PCA(n_components=min(20, n - 1, p), random_state=42).fit_transform(Xc)
    km_lbl = KMeans(n_clusters=k, n_init=8, random_state=42).fit_predict(Zp)
    sil_pca = float(silhouette_score(Zp, km_lbl)) if len(np.unique(km_lbl)) >= 2 else 0.0
    return {
        "dataset": ds_name,
        "kind": "synthetic" if ds_name.startswith("synth_v3_") else "real",
        "n": int(n),
        "p": int(p),
        "n_over_p": float(n / max(1, p)),
        "K": k,
        "class_imbalance": imbalance,
        "top_k_var_ratio": top_k_var,
        "snr_eig_ratio": snr_eig_ratio,
        "kurtosis_q95": kurt_q95,
        "outlier_fz45": float(out_d["fz45"]),
        "batch_pc1_pc2": float(batch_d.get("pc1_pc2_ratio", 1.0)),
        "batch_pr1": float(batch_d.get("pr1", 0.0)),
        "sample_norm_cv": norm_cv,
        "sil_pca20": sil_pca,
    }


def _cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    gt = np.sum(x[:, None] > y[None, :])
    lt = np.sum(x[:, None] < y[None, :])
    return float((gt - lt) / max(1, len(x) * len(y)))


def _holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()


def _analyze_split_stats(raw_df: pd.DataFrame, split_label: str, raw_for_blocked: pd.DataFrame | None = None) -> Dict[str, Any]:
    """Compute Friedman, Nemenyi CD, pairwise Wilcoxon + Holm (m=9 and m=12), bootstrap CIs, blocked bootstrap, power."""
    piv = raw_df.groupby(["dataset", "method"], as_index=False)["ari"].mean().pivot(index="dataset", columns="method", values="ari")
    piv = piv[ALL_V3_METHODS]
    n_ds, n_m = piv.shape

    chi2, p_fried = friedmanchisquare(*[piv[m].values for m in ALL_V3_METHODS])
    # Average ranks (1 = best)
    ranks = piv.rank(axis=1, ascending=False)
    mean_ranks = ranks.mean(axis=0).sort_values()

    # Nemenyi Critical Distance at alpha = 0.05 (k=13 methods)
    q_crit = float(studentized_range.ppf(0.95, n_m, np.inf) / np.sqrt(2.0))
    nemenyi_cd = float(q_crit * np.sqrt(n_m * (n_m + 1.0) / (6.0 * n_ds)))

    ref_vals = piv["specdual_ec"].values
    rng = np.random.default_rng(2026)

    comp_rows = []
    for comp in ALL_V3_METHODS:
        if comp == "specdual_ec":
            continue
        other = piv[comp].values
        diff = ref_vals - other
        mean_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1)) if n_ds > 1 else 0.0
        dz = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0
        cliffs = _cliffs_delta(ref_vals, other)

        # Paired Wilcoxon (zero_method='wilcox')
        nz = diff[np.abs(diff) > 1e-12]
        if len(nz) >= 1:
            stat_w, p_w = wilcoxon(ref_vals, other, zero_method="wilcox", alternative="two-sided")
            p_raw = float(p_w)
        else:
            p_raw = 1.0

        # Dataset-level bootstrap 95% CI (2000 resamples)
        b_means = np.empty(2000, dtype=np.float64)
        for b in range(2000):
            idx = rng.integers(0, n_ds, size=n_ds)
            b_means[b] = float(np.mean(diff[idx]))
        ci_lo, ci_hi = float(np.quantile(b_means, 0.025)), float(np.quantile(b_means, 0.975))

        # Cluster-blocked bootstrap SE across (dataset, seed) if raw runs available
        blk_se, blk_lo, blk_hi = np.nan, np.nan, np.nan
        if raw_for_blocked is not None:
            ds_list = piv.index.tolist()
            sub_ref = raw_for_blocked[raw_for_blocked["method"] == "specdual_ec"].set_index(["dataset", "seed"])["ari"]
            sub_oth = raw_for_blocked[raw_for_blocked["method"] == comp].set_index(["dataset", "seed"])["ari"]
            joined_diff = (sub_ref - sub_oth).dropna()
            ds_arrays = [joined_diff.loc[d].values for d in ds_list if d in joined_diff.index.get_level_values(0)]
            if len(ds_arrays) >= 2:
                blk_draws = np.empty(1000, dtype=np.float64)
                for b in range(1000):
                    d_sel = rng.integers(0, len(ds_arrays), size=len(ds_arrays))
                    vals_b = []
                    for di in d_sel:
                        arr = ds_arrays[di]
                        s_sel = rng.integers(0, len(arr), size=len(arr))
                        vals_b.append(float(np.mean(arr[s_sel])))
                    blk_draws[b] = float(np.mean(vals_b))
                blk_se = float(np.std(blk_draws, ddof=1))
                blk_lo, blk_hi = float(np.quantile(blk_draws, 0.025)), float(np.quantile(blk_draws, 0.975))

        w = int(np.sum(diff > 1e-4))
        t = int(np.sum(np.abs(diff) <= 1e-4))
        l = int(np.sum(diff < -1e-4))
        comp_rows.append({
            "comparator": comp,
            "is_baseline": comp in V3_BASELINE_NAMES,
            "specdual_mean": float(np.mean(ref_vals)),
            "comp_mean": float(np.mean(other)),
            "mean_diff": mean_diff,
            "ci95_lo": ci_lo,
            "ci95_hi": ci_hi,
            "blocked_se": blk_se,
            "blocked_ci95_lo": blk_lo,
            "blocked_ci95_hi": blk_hi,
            "cohens_dz": dz,
            "cliffs_d": cliffs,
            "wins": w,
            "ties": t,
            "losses": l,
            "p_raw": p_raw,
        })

    comp_df = pd.DataFrame(comp_rows)
    # m=9 Holm over the 9 baselines
    base_mask = comp_df["is_baseline"].values
    base_p_holm = _holm_adjust(comp_df.loc[base_mask, "p_raw"].tolist())
    comp_df["p_holm_9"] = np.nan
    comp_df.loc[base_mask, "p_holm_9"] = base_p_holm
    # m=12 Holm over all 12 comparators
    comp_df["p_holm_12"] = _holm_adjust(comp_df["p_raw"].tolist())

    # Verdict under preregistered rule
    verdicts = []
    for _, r in comp_df.iterrows():
        ph = r["p_holm_9"] if r["is_baseline"] else r["p_holm_12"]
        if ph < 0.05 and r["mean_diff"] > 0:
            verdicts.append("better")
        elif ph < 0.05 and r["mean_diff"] < 0:
            verdicts.append("worse")
        elif abs(r["mean_diff"]) < 0.015:
            verdicts.append("equivalent")
        else:
            verdicts.append("inconclusive")
    comp_df["verdict"] = verdicts

    # Power calculations for paired t-test approximation at n = n_ds
    df_t = max(1, n_ds - 1)
    def _power_dz(dz_target: float, alpha_lvl: float) -> float:
        crit = float(t_dist.ppf(1.0 - alpha_lvl / 2.0, df_t))
        ncp = dz_target * math.sqrt(n_ds)
        return float(1.0 - nct.cdf(crit, df_t, ncp) + nct.cdf(-crit, df_t, ncp))

    power = {
        "n_datasets": int(n_ds),
        "power_dz050_alpha005": _power_dz(0.50, 0.05),
        "power_dz080_alpha005": _power_dz(0.80, 0.05),
        "power_dz050_holm_step1_alpha00056": _power_dz(0.50, 0.05 / 9.0),
        "power_dz080_holm_step1_alpha00056": _power_dz(0.80, 0.05 / 9.0),
    }

    return {
        "split": split_label,
        "n_datasets": int(n_ds),
        "friedman_chi2": float(chi2),
        "friedman_p": float(p_fried),
        "nemenyi_cd_alpha05": nemenyi_cd,
        "mean_ranks": {str(k): float(v) for k, v in mean_ranks.items()},
        "power": power,
        "comparisons": comp_df.to_dict(orient="records"),
    }


def _generate_figures(
    fig_dir: Path,
    ho_o: pd.DataFrame,
    ho_e: pd.DataFrame,
    stats_o: Dict[str, Any],
    stats_e: Dict[str, Any],
    pert_sum: pd.DataFrame,
    props_df: pd.DataFrame,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "figure.dpi": 180})

    # Fig 1: Held-Out Oracle vs Est-K Mean ARI
    piv_o = ho_o.groupby(["dataset", "method"])["ari"].mean().unstack("method")[ALL_V3_METHODS]
    piv_e = ho_e.groupby(["dataset", "method"])["ari"].mean().unstack("method")[ALL_V3_METHODS]
    order = piv_o.mean().sort_values(ascending=True).index.tolist()
    y_pos = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    ax.barh(y_pos + 0.18, piv_o[order].mean().values, height=0.35, color="#1f6feb", label="Oracle K")
    ax.barh(y_pos - 0.18, piv_e[order].mean().values, height=0.35, color="#f97316", label="Estimated K")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order)
    ax.set_xlabel("Mean Held-Out ARI (n = 19 datasets)")
    ax.set_title("Phase 6 Held-Out Performance: Oracle K vs Estimated K")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_heldout_oracle_vs_estk.png")
    plt.close(fig)

    # Fig 2: Critical Difference Rank Plot (Oracle & Est-K side by side)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, st, ttl in [
        (axes[0], stats_o, f"Oracle K (CD = {st['nemenyi_cd_alpha05']:.2f})".replace("{st", "") if False else f"Held-Out Oracle K (CD={stats_o['nemenyi_cd_alpha05']:.2f})"),
        (axes[1], stats_e, f"Held-Out Est-K (CD={stats_e['nemenyi_cd_alpha05']:.2f})"),
    ]:
        items = sorted(st["mean_ranks"].items(), key=lambda kv: kv[1])
        names = [k for k, _ in items]
        rks = [v for _, v in items]
        colors = ["#1f6feb" if nm == "specdual_ec" else ("#64748b" if nm.startswith("specdual_") else "#334155") for nm in names]
        yp = np.arange(len(names))[::-1]
        ax.hlines(yp, 1.0, rks, colors=colors, linewidth=2.0)
        ax.scatter(rks, yp, c=colors, s=50, zorder=3)
        cd = st["nemenyi_cd_alpha05"]
        best_r = rks[0]
        ax.axvspan(best_r, best_r + cd, color="#93c5fd", alpha=0.25, label="CD threshold from rank 1")
        ax.set_yticks(yp)
        ax.set_yticklabels([f"{nm} ({r:.2f})" for nm, r in zip(names, rks)])
        ax.set_xlabel("Mean Friedman Rank (lower is better)")
        ax.set_title(ttl)
        ax.set_xlim(1.0, len(names) + 0.5)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_critical_difference_cd.png")
    plt.close(fig)

    # Fig 3: Paired Difference Forest Plot (Oracle K)
    cdf = pd.DataFrame(stats_o["comparisons"]).sort_values("mean_diff")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    yp = np.arange(len(cdf))
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.2)
    err_lo = cdf["mean_diff"] - cdf["ci95_lo"]
    err_hi = cdf["ci95_hi"] - cdf["mean_diff"]
    ax.errorbar(cdf["mean_diff"], yp, xerr=[err_lo, err_hi], fmt="o", color="#0f766e", ecolor="#0f766e", capsize=3)
    ax.set_yticks(yp)
    ax.set_yticklabels([f"vs {r['comparator']} (pH={r['p_holm_9'] if pd.notna(r['p_holm_9']) else r['p_holm_12']:.3f})" for _, r in cdf.iterrows()])
    ax.set_xlabel("Mean Held-Out ARI Difference (SpecDual-EC minus Comparator, 95% Bootstrap CI)")
    ax.set_title("Paired Held-Out ARI Gains (n = 19 datasets)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_ablation_and_delta_forest.png")
    plt.close(fig)

    # Fig 4: Perturbation Curves on Held-Out Subset
    ptypes = sorted(pert_sum["perturbation"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True, sharey=True)
    palette = {"specdual_ec": "#1f6feb", "sc3_bulk": "#16a34a", "safe_hc": "#f97316", "spectral": "#9333ea", "kmeans": "#64748b"}
    for ax, pt in zip(axes.ravel(), ptypes):
        sub = pert_sum[pert_sum["perturbation"] == pt]
        for mname, col in palette.items():
            ms = sub[sub["method"] == mname].sort_values("level")
            ax.plot(ms["level"], ms["ari"], marker="o", label=mname, color=col, linewidth=2.0 if mname == "specdual_ec" else 1.3)
        ax.set_title(pt)
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Held-Out Robustness Curves (6 Datasets x 6 Perturbations x 3 Seeds)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_heldout_perturbation_curves.png")
    plt.close(fig)

    # Fig 5: Subgroup Performance Heatmap
    m_sub = piv_o.join(props_df.set_index("dataset"))
    subgroups = {
        "All Held-Out (19)": m_sub.index.tolist(),
        "Real Bio/Omics (15)": m_sub[m_sub["kind"] == "real"].index.tolist(),
        "High-D (p>=1000, 12)": m_sub[m_sub["p"] >= 1000].index.tolist(),
        "Low-D Tabular (p<100, 5)": m_sub[m_sub["p"] < 100].index.tolist(),
        "Multi-Class (K>=3, 7)": m_sub[m_sub["K"] >= 3].index.tolist(),
        "Imbalanced (>=2.0, 8)": m_sub[m_sub["class_imbalance"] >= 2.0].index.tolist(),
        "Synthetic Suite (4)": m_sub[m_sub["kind"] == "synthetic"].index.tolist(),
    }
    cols_show = ["specdual_ec", "specdual_uniform", "specdual_noscreen", "sc3_bulk", "safe_hc", "spectral", "agglomerative", "kmeans"]
    hm = np.array([[piv_o.loc[dlist, c].mean() for c in cols_show] for dlist in subgroups.values()])
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    im = ax.imshow(hm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.55, float(hm.max())))
    ax.set_xticks(np.arange(len(cols_show)))
    ax.set_xticklabels(cols_show, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(subgroups)))
    ax.set_yticklabels(list(subgroups.keys()))
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            ax.text(j, i, f"{hm[i, j]:.3f}", ha="center", va="center", color="white" if hm[i, j] > 0.35 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, label="Mean Oracle ARI")
    ax.set_title("Phase 6 Held-Out Subgroup Mean ARI Heatmap")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_subgroup_heatmap.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    raw_dir = ROOT / "results_v3" / "raw"
    agg_dir = ROOT / "results_v3" / "aggregated"
    fig_dir = ROOT / "results_v3" / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    # 1. Held-out main runs: 19 datasets x 13 methods x 10 seeds x {oracle, estimated_k}
    oracle_rows: List[Dict[str, Any]] = []
    estk_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs_o = [ex.submit(_run_one_heldout_seed, ds, s, "oracle") for ds in HELDOUT_V3_DATASETS for s in range(42, 52)]
        futs_e = [ex.submit(_run_one_heldout_seed, ds, s, "estimated_k") for ds in HELDOUT_V3_DATASETS for s in range(42, 52)]
        for f in as_completed(futs_o):
            oracle_rows.extend(f.result())
        for f in as_completed(futs_e):
            estk_rows.extend(f.result())

    df_ho_o = pd.DataFrame(oracle_rows)
    df_ho_e = pd.DataFrame(estk_rows)
    df_ho_o.to_csv(raw_dir / "heldout_oracle_runs.csv", index=False)
    df_ho_e.to_csv(raw_dir / "heldout_estk_runs.csv", index=False)

    sum_ho_o = df_ho_o.groupby(["dataset", "method"], as_index=False)[
        ["ari", "nmi", "ami", "purity", "silhouette", "davies_bouldin", "dunn", "noise_frac", "runtime_sec"]
    ].mean()
    sum_ho_e = df_ho_e.groupby(["dataset", "method"], as_index=False)[
        ["ari", "nmi", "ami", "purity", "k_found", "k_true", "k_abs_err", "noise_frac", "runtime_sec"]
    ].mean()
    sum_ho_o.to_csv(agg_dir / "heldout_oracle_summary.csv", index=False)
    sum_ho_e.to_csv(agg_dir / "heldout_estk_summary.csv", index=False)

    # 2. Downstream CV validation (19 datasets x 13 methods x first 3 seeds)
    ds_cv_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs_cv = [ex.submit(_run_one_downstream, ds, s) for ds in HELDOUT_V3_DATASETS for s in (42, 43, 44)]
        for f in as_completed(futs_cv):
            ds_cv_rows.extend(f.result())
    df_cv = pd.DataFrame(ds_cv_rows)
    df_cv.to_csv(raw_dir / "heldout_downstream_cv.csv", index=False)
    sum_cv = df_cv.groupby(["method", "classifier"], as_index=False)[["cv_cluster_acc", "cv_cluster_f1", "oof_true_ari"]].mean()
    sum_cv.to_csv(agg_dir / "heldout_downstream_summary.csv", index=False)

    # 3. Held-out perturbation curves (6 datasets x 6 perturbations x 4 levels x 3 seeds)
    ptypes = ["gaussian", "t_noise", "dropout", "norm_scale", "batch_shift", "outliers"]
    levels = [0.0, 0.25, 0.50, 0.75]
    pert_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs_p = [
            ex.submit(_run_one_perturb_v3, ds, pt, lv, sd)
            for ds in ROBUST_SUBSET_V3
            for pt in ptypes
            for lv in levels
            for sd in (42, 43, 44)
        ]
        for f in as_completed(futs_p):
            pert_rows.extend(f.result())
    df_pert = pd.DataFrame(pert_rows)
    df_pert.to_csv(raw_dir / "heldout_perturbation_curves.csv", index=False)
    pert_sum = df_pert.groupby(["perturbation", "level", "method"], as_index=False)[["ari", "nmi"]].mean()
    pert_sum.to_csv(agg_dir / "heldout_perturbation_summary.csv", index=False)

    # 4. Held-out dataset properties
    props_df = pd.DataFrame([_compute_heldout_properties(ds) for ds in HELDOUT_V3_DATASETS])
    props_df.to_csv(agg_dir / "heldout_dataset_properties.csv", index=False)

    # 5. Statistics on Held-Out (n=19), Dev (n=23), Combined (n=42)
    dev_o_raw = pd.concat([
        pd.read_csv(raw_dir / "dev_baselines_oracle.csv"),
        pd.read_csv(raw_dir / "dev_newalgo_oracle.csv").query("dataset != 'bladderbatch'"),
    ], ignore_index=True)
    dev_e_raw = pd.concat([
        pd.read_csv(raw_dir / "dev_baselines_estk.csv"),
        pd.read_csv(raw_dir / "dev_newalgo_estk.csv").query("dataset != 'bladderbatch'"),
    ], ignore_index=True)

    comb_o_raw = pd.concat([dev_o_raw, df_ho_o], ignore_index=True)
    comb_e_raw = pd.concat([dev_e_raw, df_ho_e], ignore_index=True)

    st_ho_o = _analyze_split_stats(df_ho_o, "heldout_oracle", raw_for_blocked=df_ho_o)
    st_ho_e = _analyze_split_stats(df_ho_e, "heldout_estk", raw_for_blocked=df_ho_e)
    st_dev_o = _analyze_split_stats(dev_o_raw, "dev_oracle", raw_for_blocked=None)
    st_dev_e = _analyze_split_stats(dev_e_raw, "dev_estk", raw_for_blocked=None)
    st_comb_o = _analyze_split_stats(comb_o_raw, "combined_oracle", raw_for_blocked=None)
    st_comb_e = _analyze_split_stats(comb_e_raw, "combined_estk", raw_for_blocked=None)

    # Compute m=24 combined Holm over (9 oracle baseline comparisons + 9 estK baseline comparisons = 18 baselines, or 12+12=24 all)
    p24 = [r["p_raw"] for r in st_ho_o["comparisons"]] + [r["p_raw"] for r in st_ho_e["comparisons"]]
    p24_adj = _holm_adjust(p24)
    for i, r in enumerate(st_ho_o["comparisons"]):
        r["p_holm_24_family"] = p24_adj[i]
    for i, r in enumerate(st_ho_e["comparisons"]):
        r["p_holm_24_family"] = p24_adj[len(st_ho_o["comparisons"]) + i]

    all_stats = {
        "heldout_oracle": st_ho_o,
        "heldout_estk": st_ho_e,
        "dev_oracle": st_dev_o,
        "dev_estk": st_dev_e,
        "combined_oracle": st_comb_o,
        "combined_estk": st_comb_e,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    (agg_dir / "heldout_statistics.json").write_text(json.dumps(all_stats, indent=2), encoding="utf-8")

    # 6. Figures
    _generate_figures(fig_dir, df_ho_o, df_ho_e, st_ho_o, st_ho_e, pert_sum, props_df)

    # Print headline results
    ho_lead_o = sum_ho_o.groupby("method", as_index=False)[["ari", "nmi", "runtime_sec"]].mean().sort_values("ari", ascending=False)
    ho_lead_e = sum_ho_e.groupby("method", as_index=False)[["ari", "nmi", "k_found", "k_abs_err"]].mean().sort_values("ari", ascending=False)
    print("\n=== HELD-OUT (n=19) ORACLE LEADERBOARD ===")
    print(ho_lead_o.round(4).to_string(index=False))
    print("\n=== HELD-OUT (n=19) EST-K LEADERBOARD ===")
    print(ho_lead_e.round(4).to_string(index=False))
    print(f"\nFriedman Held-Out Oracle (n=19): chi2={st_ho_o['friedman_chi2']:.4f}, p={st_ho_o['friedman_p']:.6g}")
    print(f"Friedman Held-Out Est-K  (n=19): chi2={st_ho_e['friedman_chi2']:.4f}, p={st_ho_e['friedman_p']:.6g}")
    print(f"Friedman Combined Oracle (n=42): chi2={st_comb_o['friedman_chi2']:.4f}, p={st_comb_o['friedman_p']:.6g}")
    print(f"[Phase 6] Complete in {all_stats['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
