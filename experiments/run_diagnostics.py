"""Phase 6 diagnostic experiments linking algorithmic mechanisms to data properties."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import load_dataset  # noqa: E402
from src.baselines import DIVIGatingBaseline, GMM3WDCEBaseline, KMeansBaseline, SDGCABaseline, StandardConsensusBaseline  # noqa: E402
from src.nacc import NACC  # noqa: E402


def diag_feature_recovery() -> Dict[str, Any]:
    """Diagnostic 1: On synth_sparse_highdim, verify whether GA/PSO & DIVI recover the 30 true informative features."""
    summary = json.loads((ROOT / "data" / "dataset_summary.json").read_text(encoding="utf-8"))
    true_idx = set(summary["synth_sparse_highdim"]["synthetic_meta"]["informative_indices"])
    X, y = load_dataset("synth_sparse_highdim", standardize=True)
    p = X.shape[1]
    noise_idx = [i for i in range(p) if i not in true_idx]
    true_list = sorted(true_idx)

    out = {}
    for name, model in [
        ("DIVI_2026", DIVIGatingBaseline()),
        ("NACC_V6_hybrid", NACC(variant="V6", opt_mode="hybrid", n_partitions=24, pop_size=8, n_iters=6)),
        ("NACC_V6_ga", NACC(variant="V6", opt_mode="ga", n_partitions=24, pop_size=8, n_iters=6)),
        ("NACC_V6_pso", NACC(variant="V6", opt_mode="pso", n_partitions=24, pop_size=8, n_iters=6)),
        ("NACC_V6_filter", NACC(variant="V6", opt_mode="filter", n_partitions=24)),
    ]:
        model.fit(X, n_clusters=4, seed=42)
        fw = model.get_reliability().get("feature_weights", np.ones(p))
        top30 = set(np.argsort(fw)[::-1][:30].tolist())
        recall_at_30 = float(len(top30 & true_idx) / len(true_idx))
        mean_w_true = float(np.mean(fw[true_list]))
        mean_w_noise = float(np.mean(fw[noise_idx]))
        ari = float(adjusted_rand_score(y, model.predict_labels()))
        out[name] = {
            "ari": ari,
            "top30_true_recall": recall_at_30,
            "mean_w_informative": mean_w_true,
            "mean_w_noise": mean_w_noise,
            "signal_to_noise_weight_ratio": float(mean_w_true / max(mean_w_noise, 1e-8)),
        }
    return out


def diag_batch_confounding() -> Dict[str, Any]:
    """Diagnostic 2: On synth_batch_shift, measure ARI with true class vs ARI with nuisance batch label."""
    summary = json.loads((ROOT / "data" / "dataset_summary.json").read_text(encoding="utf-8"))
    batch_y = np.array(summary["synth_batch_shift"]["synthetic_meta"]["batch_labels"], dtype=int)
    X, y = load_dataset("synth_batch_shift", standardize=True)

    models = [
        ("KMeans", KMeansBaseline()),
        ("StdConsensus_EAC", StandardConsensusBaseline(n_partitions=20)),
        ("Lit_SDGCA_2024", SDGCABaseline(n_partitions=20)),
        ("Lit_DIVI_2026", DIVIGatingBaseline()),
        ("Lit_GMM3WD_2026", GMM3WDCEBaseline(n_partitions=20)),
        ("NACC_V2", NACC(variant="V2", n_partitions=24)),
        ("NACC_V6_hybrid", NACC(variant="V6", opt_mode="hybrid", n_partitions=24, pop_size=8, n_iters=6)),
    ]
    out = {}
    for name, m in models:
        m.fit(X, n_clusters=3, seed=42)
        lbl = m.predict_labels()
        out[name] = {
            "ari_true_class": float(adjusted_rand_score(y, lbl)),
            "ari_batch_nuisance": float(adjusted_rand_score(batch_y, lbl)),
        }
    return out


def diag_hetero_core_halo() -> Dict[str, Any]:
    """Diagnostic 3: On synth_hetero_reliability, check sample stability & Core/Halo/Uncertain per ground-truth class."""
    X, y = load_dataset("synth_hetero_reliability", standardize=True)
    m = NACC(variant="V6", opt_mode="hybrid", n_partitions=24, pop_size=8, n_iters=6)
    m.fit(X, n_clusters=3, seed=42)
    rel = m.get_reliability()
    stab = rel["stability_scores"]
    groups = rel["groups"]

    per_class = {}
    for c in range(3):
        mask = y == c
        per_class[f"true_class_{c}"] = {
            "mean_sample_stability": float(np.mean(stab[mask])),
            "std_sample_stability": float(np.std(stab[mask])),
            "core_frac": float(np.mean(groups[mask] == "Core")),
            "halo_frac": float(np.mean(groups[mask] == "Halo")),
            "uncertain_frac": float(np.mean(groups[mask] == "Uncertain")),
        }
    return {
        "ari": float(adjusted_rand_score(y, m.predict_labels())),
        "per_true_class": per_class,
    }


def main() -> None:
    diag = {
        "diag1_feature_recovery_synth_sparse": diag_feature_recovery(),
        "diag2_batch_confounding_synth_batch": diag_batch_confounding(),
        "diag3_core_halo_synth_hetero": diag_hetero_core_halo(),
    }
    out_path = ROOT / "results" / "aggregated" / "diagnostics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("[Diagnostics] Saved ->", out_path, flush=True)


if __name__ == "__main__":
    main()
