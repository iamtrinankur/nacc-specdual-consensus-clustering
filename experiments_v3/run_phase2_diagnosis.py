"""Phase 2: Evaluate all 9 baselines on 23 dev datasets & run causal failure diagnostics."""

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

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_v2.loader_v2 import DEV_DATASETS, HELDOUT_DATASETS, load_bladderbatch, load_dataset_v2  # noqa: E402
from src.extensions_v2.auto_nacc import diagnose_data_regime  # noqa: E402
from src.improvements.batch_deconfound import detect_and_deflate_batch_factor  # noqa: E402
from src.improvements.pareto_feature_opt import compute_winsor_bc_gates  # noqa: E402
from src.nacc.base_clustering import compute_divi_feature_gates, generate_noise_aware_base_partitions  # noqa: E402
from src.nacc.feature_opt import evaluate_feature_objective  # noqa: E402
from src.newalgo.baselines_v3 import V3_BASELINE_NAMES, build_v3_baselines  # noqa: E402
from src.utils import compute_external_metrics, compute_internal_metrics  # noqa: E402


ALL_DEV_23: List[str] = list(DEV_DATASETS) + list(HELDOUT_DATASETS)


def _run_one_dev_seed(ds_name: str, seed: int, k_mode: str) -> List[Dict[str, Any]]:
    X, y = load_dataset_v2(ds_name, standardize=True)
    k_true = int(len(np.unique(y)))
    n_arg = k_true if k_mode == "oracle" else None
    models = build_v3_baselines()
    rows: List[Dict[str, Any]] = []
    for mname in V3_BASELINE_NAMES:
        m = models[mname]
        if seed == 42 and k_mode == "oracle":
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
        rows.append({
            "dataset": ds_name,
            "seed": seed,
            "k_mode": k_mode,
            "method": mname,
            "k_true": k_true,
            "k_found": int(len(np.unique(lbl))),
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


def compute_dataset_properties(ds_name: str) -> Dict[str, Any]:
    if ds_name == "bladderbatch":
        b = load_bladderbatch(standardize=True)
        X, y = b["X"], b["y_cancer"]
    else:
        X, y = load_dataset_v2(ds_name, standardize=True)
    n, p = X.shape
    k = int(len(np.unique(y)))
    _, cnts = np.unique(y, return_counts=True)
    imbalance = float(cnts.max() / max(1, cnts.min()))

    # Label-free discrete/binary feature check
    discrete_frac = float(np.mean([len(np.unique(X[:, j])) <= 10 for j in range(min(p, 500))]))

    # PCA spectral signal proxy (top-k vs median eigenvalue)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    eigs = s ** 2
    e_var = eigs / max(float(np.sum(eigs)), 1e-12)
    top_k_var = float(np.sum(e_var[:k]))
    med_eig = float(np.median(eigs)) if len(eigs) > 0 else 1.0
    snr_eig_ratio = float(np.mean(eigs[:k]) / max(med_eig, 1e-12))

    # Sparsity / multimodality & kurtosis
    bc = compute_winsor_bc_gates(X)
    sparse_hi_frac = float(np.mean(bc > 0.75))
    kurt_vals = kurtosis(X, axis=0, fisher=True, nan_policy="omit")
    kurt_q95 = float(np.nanquantile(kurt_vals, 0.95))
    kurt_med = float(np.nanmedian(kurt_vals))

    # Outlier tail & batch strength
    _, out_d = diagnose_data_regime(X, n_clusters=k, seed=42)
    batch_d = out_d.get("batch_info", {})

    # Sample-norm heterogeneity (causes Euclidean centroid instability vs cosine/correlation)
    s_norms = np.linalg.norm(X, axis=1)
    norm_cv = float(np.std(s_norms) / max(float(np.mean(s_norms)), 1e-12))

    # Cluster overlap proxy in top-20 PCA
    Zp = PCA(n_components=min(20, n - 1, p), random_state=42).fit_transform(Xc)
    km_lbl = KMeans(n_clusters=k, n_init=8, random_state=42).fit_predict(Zp)
    sil_pca = float(silhouette_score(Zp, km_lbl)) if len(np.unique(km_lbl)) >= 2 else 0.0

    return {
        "dataset": ds_name,
        "n": int(n),
        "p": int(p),
        "n_over_p": float(n / max(1, p)),
        "K": k,
        "class_imbalance": imbalance,
        "discrete_feat_frac": discrete_frac,
        "top_k_var_ratio": top_k_var,
        "snr_eig_ratio": snr_eig_ratio,
        "winsor_bc_hi_frac": sparse_hi_frac,
        "kurtosis_median": kurt_med,
        "kurtosis_q95": kurt_q95,
        "outlier_fz45": float(out_d["fz45"]),
        "outlier_q95_ratio": float(out_d["q95_knn_ratio"]),
        "batch_pc1_pc2": float(batch_d.get("pc1_pc2_ratio", 1.0)),
        "batch_pr1": float(batch_d.get("pr1", 0.0)),
        "sample_norm_cv": norm_cv,
        "sil_pca20": sil_pca,
    }


def run_causal_diagnostics(prop_df: pd.DataFrame) -> Dict[str, Any]:
    """Run controlled causal diagnostics testing why GA/PSO NACC lost vs simple methods."""
    # Load historical NACC results across all 23 datasets
    comb = pd.read_csv(ROOT / "results_v2" / "raw" / "combined_benchmark_runs.csv")
    ds_ari = comb.groupby(["dataset", "method"], as_index=False)["ari"].mean().pivot(
        index="dataset", columns="method", values="ari"
    )

    # Diagnostic 1: Does F(W) correlate with true ARI on winning vs losing datasets?
    probe_sets = {
        "losing_omics": ["dlbcl", "gli", "ovarian", "prostate"],
        "winning_omics": ["lung", "srbct", "lymphoma3", "synth_imbalanced_omics"],
    }
    d1_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(123)
    for grp, dlist in probe_sets.items():
        for ds in dlist:
            X, y = load_dataset_v2(ds, standardize=True, max_features=300)
            k = int(len(np.unique(y)))
            p_eff = X.shape[1]
            divi = compute_divi_feature_gates(X)
            # Build fixed perturbed views and baseline labels once per dataset
            perturbed_views = []
            for r in range(3):
                Xp = X + rng.normal(0.0, 0.20 + 0.05 * r, size=X.shape)
                keep = rng.random(p_eff) >= 0.20
                if not np.any(keep):
                    keep[0] = True
                Xp[:, ~keep] = 0.0
                perturbed_views.append(Xp)
            clean_lbl = KMeans(
                n_clusters=min(max(2, k), max(2, X.shape[0] - 1)), n_init=3, max_iter=50, random_state=42
            ).fit_predict(X)

            fw_vals, ari_vals = [], []
            for trial in range(18):
                if trial == 0:
                    w = divi.copy()
                elif trial == 1:
                    w = np.ones(p_eff, dtype=np.float64)
                else:
                    w = np.clip(divi * rng.uniform(0.1, 1.0, size=p_eff) + rng.uniform(0.0, 0.4, size=p_eff), 0.05, 1.0)
                fw, _ = evaluate_feature_objective(
                    X, w, n_clusters=k, perturbed_views=perturbed_views, clean_labels=clean_lbl,
                    lambdas=(0.40, 0.25, 0.25, 0.10),
                )
                Xw = X * w[None, :]
                pred = KMeans(n_clusters=k, n_init=5, random_state=42 + trial).fit_predict(Xw)
                ari = float(adjusted_rand_score(y, pred))
                fw_vals.append(float(fw))
                ari_vals.append(ari)
            r_p = float(pearsonr(fw_vals, ari_vals).statistic) if np.std(ari_vals) > 1e-8 else 0.0
            r_s = float(spearmanr(fw_vals, ari_vals).statistic) if np.std(ari_vals) > 1e-8 else 0.0
            d1_rows.append({"group": grp, "dataset": ds, "pearson_fw_ari": r_p, "spearman_fw_ari": r_s})

    d1_df = pd.DataFrame(d1_rows)

    # Diagnostic 2: Correlate NACC gains across all 23 datasets with intrinsic data properties
    m_df = prop_df[prop_df["dataset"].isin(ALL_DEV_23)].copy()
    m_df["delta_v3_v2"] = m_df["dataset"].map(lambda d: float(ds_ari.loc[d, "NACC_V3_hybrid"] - ds_ari.loc[d, "NACC_V2"]))
    m_df["delta_v6_spec"] = m_df["dataset"].map(lambda d: float(ds_ari.loc[d, "NACC_V6_hybrid"] - ds_ari.loc[d, "Spectral"]))
    m_df["delta_v6_filt"] = m_df["dataset"].map(lambda d: float(ds_ari.loc[d, "NACC_V6_hybrid"] - ds_ari.loc[d, "NACC_V6_filter"]))
    m_df["delta_v6_v4"] = m_df["dataset"].map(lambda d: float(ds_ari.loc[d, "NACC_V6_hybrid"] - ds_ari.loc[d, "NACC_V4_hybrid"]))

    corr_table = {}
    for target in ["delta_v3_v2", "delta_v6_spec", "delta_v6_filt", "delta_v6_v4"]:
        corr_table[target] = {}
        for feat in ["n_over_p", "snr_eig_ratio", "kurtosis_q95", "sample_norm_cv", "sil_pca20", "outlier_fz45", "class_imbalance"]:
            rho, pval = spearmanr(m_df[feat].values, m_df[target].values)
            corr_table[target][feat] = {"rho": float(rho), "p_raw": float(pval)}

    # Diagnostic 3: Does ensemble diversity predict when consensus weighting (V6 - V4) helps?
    div_rows = []
    for ds in ALL_DEV_23:
        X, y = load_dataset_v2(ds, standardize=True)
        k = int(len(np.unique(y)))
        parts = generate_noise_aware_base_partitions(X, n_clusters=k, n_partitions=12, seed=42)
        nmis = []
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                mask = parts[i]["present_mask"] & parts[j]["present_mask"]
                if np.sum(mask) > k + 2:
                    nmis.append(float(normalized_mutual_info_score(parts[i]["labels"][mask], parts[j]["labels"][mask])))
        mean_div = float(1.0 - np.mean(nmis)) if nmis else 0.0
        div_rows.append({
            "dataset": ds,
            "base_diversity": mean_div,
            "delta_v6_v4": float(ds_ari.loc[ds, "NACC_V6_hybrid"] - ds_ari.loc[ds, "NACC_V4_hybrid"]),
            "delta_v6_v2": float(ds_ari.loc[ds, "NACC_V6_hybrid"] - ds_ari.loc[ds, "NACC_V2"]),
        })
    div_df = pd.DataFrame(div_rows)
    div_rho_v6v4, div_p_v6v4 = spearmanr(div_df["base_diversity"], div_df["delta_v6_v4"])
    div_rho_v6v2, div_p_v6v2 = spearmanr(div_df["base_diversity"], div_df["delta_v6_v2"])

    return {
        "d1_fw_ari_by_ds": d1_rows,
        "d1_mean_spearman_losing": float(d1_df[d1_df["group"] == "losing_omics"]["spearman_fw_ari"].mean()),
        "d1_mean_spearman_winning": float(d1_df[d1_df["group"] == "winning_omics"]["spearman_fw_ari"].mean()),
        "d2_property_correlations": corr_table,
        "d3_diversity_vs_v6_v4": {"rho": float(div_rho_v6v4), "p_raw": float(div_p_v6v4)},
        "d3_diversity_vs_v6_v2": {"rho": float(div_rho_v6v2), "p_raw": float(div_p_v6v2)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--diagnostics-only", action="store_true")
    args = parser.parse_args()

    raw_dir = ROOT / "results_v3" / "raw"
    agg_dir = ROOT / "results_v3" / "aggregated"
    raw_dir.mkdir(parents=True, exist_ok=True)
    agg_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if args.diagnostics_only and (raw_dir / "dev_baselines_oracle.csv").exists() and (agg_dir / "dev_dataset_properties.csv").exists():
        df_o = pd.read_csv(raw_dir / "dev_baselines_oracle.csv")
        prop_df = pd.read_csv(agg_dir / "dev_dataset_properties.csv")
    else:
        # 1. Run all 9 baselines on all 23 dev datasets (oracle x 10 seeds + estK x 5 seeds)
        oracle_rows: List[Dict[str, Any]] = []
        estk_rows: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs_o = [ex.submit(_run_one_dev_seed, ds, s, "oracle") for ds in ALL_DEV_23 for s in range(42, 52)]
            futs_e = [ex.submit(_run_one_dev_seed, ds, s, "estimated_k") for ds in ALL_DEV_23 for s in range(42, 47)]
            for f in as_completed(futs_o):
                oracle_rows.extend(f.result())
            for f in as_completed(futs_e):
                estk_rows.extend(f.result())

        df_o = pd.DataFrame(oracle_rows)
        df_e = pd.DataFrame(estk_rows)
        df_o.to_csv(raw_dir / "dev_baselines_oracle.csv", index=False)
        df_e.to_csv(raw_dir / "dev_baselines_estk.csv", index=False)

        sum_o = df_o.groupby(["dataset", "method"], as_index=False)[["ari", "nmi", "silhouette", "runtime_sec", "noise_frac"]].mean()
        sum_e = df_e.groupby(["dataset", "method"], as_index=False)[["ari", "nmi", "k_found", "k_true"]].mean()
        sum_o.to_csv(agg_dir / "dev_baselines_summary_oracle.csv", index=False)
        sum_e.to_csv(agg_dir / "dev_baselines_summary_estk.csv", index=False)

        # 2. Compute dataset properties across all 23 dev + bladderbatch
        props = [compute_dataset_properties(ds) for ds in ALL_DEV_23 + ["bladderbatch"]]
        prop_df = pd.DataFrame(props)
        prop_df.to_csv(agg_dir / "dev_dataset_properties.csv", index=False)

    # 3. Causal diagnostics
    diag = run_causal_diagnostics(prop_df)
    diag["elapsed_sec"] = float(time.perf_counter() - t0)
    (agg_dir / "phase2_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    # Print quick summary
    ranks = df_o.groupby(["dataset", "method"], as_index=False)["ari"].mean()
    overall = ranks.groupby("method", as_index=False)["ari"].mean().sort_values("ari", ascending=False)
    print(overall.to_string(index=False))
    print(f"[Phase 2] Complete in {diag['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
