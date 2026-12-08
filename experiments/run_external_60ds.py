"""End-to-end 60-dataset benchmark runner for DMSC_GLS_Datasets.zip (external_datasets/).

Implements exact frozen execution for n <= 3,000 and an O(n) Landmark / Out-of-Sample
wrapper (m = 1,500) strictly for n > 3,000 on O(n^2)/O(n^3) methods, keeping
src/newalgo/specdual_ec.py and all frozen MP3 files completely untouched.

Outputs:
  - results/external_60ds_telemetry.json
  - results/external_60ds_raw.csv (with used_landmark_wrapper and landmark_m columns)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
EXT_ROOT = ROOT / "external_datasets"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from data.loader import get_manifest, list_datasets, load_dataset  # noqa: E402
from src.extensions_v2 import NACC_Auto, NACC_Scalable  # noqa: E402
from src.nacc import NACC  # noqa: E402
from src.newalgo.baselines_v3 import V3_BASELINE_NAMES, build_v3_baselines  # noqa: E402
from src.newalgo.specdual_ec import V3_NEWALGO_NAMES, build_v3_newalgo_suite  # noqa: E402


RESULTS_DIR = ROOT / "results"
RAW_CSV_PATH = RESULTS_DIR / "external_60ds_raw.csv"
TELEMETRY_PATH = RESULTS_DIR / "external_60ds_telemetry.json"

CANONICAL_COLUMNS: List[str] = [
    "dataset",
    "source",
    "kind",
    "subgroup",
    "n_samples",
    "n_features_raw",
    "n_features_clean",
    "k_true",
    "k_mode",
    "seed",
    "method",
    "family",
    "status",
    "error_msg",
    "k_hat",
    "k_abs_err",
    "ari",
    "nmi",
    "noise_frac",
    "runtime_sec",
    "peak_mem_mb",
    "used_landmark_wrapper",
    "landmark_m",
]

LANDMARK_THRESHOLD_N = 3000
LANDMARK_M = 1500
SIL_SUBSAMPLE_N = 2000

ALL_METHODS: List[Tuple[str, str, bool]] = (
    [("specdual_ec", "primary", True)]
    + [(m, "ablation", True) for m in V3_NEWALGO_NAMES if m != "specdual_ec"]
    + [(m, "baseline_v3", True) for m in V3_BASELINE_NAMES]
    + [
        ("NACC_V6_filter", "nacc_v1", False),
        ("NACC_V6_hybrid", "nacc_v1", False),
        ("NACC_Auto", "nacc_v2", False),
        ("NACC_Scalable", "nacc_v2_scalable", False),
    ]
)

QUADRATIC_LANDMARK_METHODS = {
    "specdual_ec",
    "specdual_noscreen",
    "specdual_uniform",
    "specdual_euconly",
    "sc3_bulk",
    "safe_hc",
    "monti_cc",
    "spectral",
    "agglomerative",
    "NACC_V6_filter",
    "NACC_V6_hybrid",
    "NACC_Auto",
}


def should_use_landmark(n: int, method_name: str) -> bool:
    """Activate O(n) Landmark wrapper strictly when n > 3,000 for quadratic methods."""
    if n <= LANDMARK_THRESHOLD_N:
        return False
    if method_name in QUADRATIC_LANDMARK_METHODS:
        return True
    # NACC_Scalable runs natively up to har/dry_bean (<=15k); switches to Landmark at >=60k where 24x(n x 256) exceeds RAM
    if method_name == "NACC_Scalable" and n > 15000:
        return True
    return False


def collect_telemetry() -> Dict[str, Any]:
    """Measure live CPU, RAM, BLAS env, and thermal sensor state."""
    phys = psutil.cpu_count(logical=False) or 1
    logi = psutil.cpu_count(logical=True) or phys
    cpu_pct = float(psutil.cpu_percent(interval=0.5))
    vm = psutil.virtual_memory()
    avail_gb = float(vm.available / (1024**3))
    total_gb = float(vm.total / (1024**3))

    cpu_temp_info = "unavailable (psutil.sensors_temperatures unsupported on Windows; ACPI ThermalZone inaccessible without elevation; Win32_TemperatureProbe empty)"
    try:
        if hasattr(psutil, "sensors_temperatures"):
            temps = psutil.sensors_temperatures()
            if temps:
                cpu_temp_info = json.dumps(temps)
    except Exception:
        pass

    gpu_info = "unavailable"
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,memory.total,memory.free", "--format=csv,noheader"],
            text=True,
            capture_output=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            gpu_info = r.stdout.strip()
    except Exception:
        pass

    ram_cap = max(1, int(avail_gb // 2.0))
    cpu_cap = max(1, min(phys // 2, 4))
    safe_workers = max(1, min(ram_cap, cpu_cap))
    if cpu_pct > 75.0:
        safe_workers = 1

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_physical_cores": int(phys),
        "cpu_logical_cores": int(logi),
        "cpu_util_percent": cpu_pct,
        "ram_total_gb": round(total_gb, 3),
        "ram_available_gb": round(avail_gb, 3),
        "ram_used_percent": float(vm.percent),
        "cpu_temperature": cpu_temp_info,
        "gpu_telemetry": gpu_info,
        "blas_threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "unset"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", "unset"),
        },
        "workers_normal": int(safe_workers),
        "workers_large_n": 1,
        "landmark_threshold_n": LANDMARK_THRESHOLD_N,
        "landmark_m": LANDMARK_M,
        "silhouette_subsample_n": SIL_SUBSAMPLE_N,
    }


def preprocess_features(X: np.ndarray) -> np.ndarray:
    """Strictly unlabeled preprocessing matching the repo protocol (median impute, drop const, StandardScaler)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if np.isnan(X_arr).any() or np.isinf(X_arr).any():
        X_arr = np.where(np.isfinite(X_arr), X_arr, np.nan)
        X_arr = SimpleImputer(strategy="median").fit_transform(X_arr)
    stds = np.std(X_arr, axis=0)
    keep = stds > 1e-12
    if not np.all(keep):
        X_arr = X_arr[:, keep]
    X_scaled = StandardScaler().fit_transform(X_arr)
    return np.ascontiguousarray(X_scaled, dtype=np.float64)


def build_method(method_name: str) -> Any:
    v3_new = build_v3_newalgo_suite()
    if method_name in v3_new:
        return v3_new[method_name]
    v3_base = build_v3_baselines()
    if method_name in v3_base:
        return v3_base[method_name]
    if method_name == "NACC_V6_filter":
        return NACC(variant="V6", opt_mode="filter")
    if method_name == "NACC_V6_hybrid":
        return NACC(variant="V6", opt_mode="hybrid", pop_size=10, n_iters=8)
    if method_name == "NACC_Auto":
        return NACC_Auto()
    if method_name == "NACC_Scalable":
        return NACC_Scalable()
    raise KeyError(f"Unknown method: {method_name}")


def classify_dataset(ds_id: str, kind: str, n: int, p: int) -> str:
    if kind == "synthetic":
        return "synthetic"
    if n >= 10000:
        return "large_n"
    if p > n:
        return "high_d_omics"
    return "clinical_uci_tabular"


def _assign_nearest_centroids_chunked(
    X: np.ndarray,
    centroids: np.ndarray,
    chunk_size: int = 50000,
) -> np.ndarray:
    """Assign all N samples to nearest Euclidean centroid in standardized space using O(chunk * K) memory."""
    n = X.shape[0]
    lbl = np.empty(n, dtype=int)
    c_sq = np.sum(centroids * centroids, axis=1)[None, :]  # (1, K)
    c_t = centroids.T
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        Xc = X[start:end]
        # Squared Euclidean distance up to constant ||x||^2 per row -> argmin(c_sq - 2 * Xc @ c_t)
        scores = c_sq - 2.0 * (Xc @ c_t)
        lbl[start:end] = np.argmin(scores, axis=1).astype(int)
    return lbl


def _fit_landmark_wrapper(
    X: np.ndarray,
    method_name: str,
    n_arg: Optional[int],
    seed: int,
    m: int = LANDMARK_M,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Seed-matched O(n) Landmark out-of-sample clustering wrapper (zero label leakage)."""
    n = int(X.shape[0])
    m_use = min(m, n)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=m_use, replace=False))
    X_land = np.ascontiguousarray(X[idx], dtype=np.float64)

    model = build_method(method_name)
    model.fit(X_land, n_clusters=n_arg, seed=seed)
    lbl_land = np.asarray(model.predict_labels(), dtype=int)
    rel = model.get_reliability() if hasattr(model, "get_reliability") else {}

    uniq_c = sorted(int(c) for c in np.unique(lbl_land) if c >= 0)
    if len(uniq_c) <= 1:
        return np.zeros(n, dtype=int), rel

    remap = {cid: j for j, cid in enumerate(uniq_c)}
    lbl_land_mapped = np.array([remap[int(c)] for c in lbl_land], dtype=int)
    centroids = np.vstack([X_land[lbl_land == cid].mean(axis=0) for cid in uniq_c])

    # Assign remaining N - m samples to nearest centroid in chunked batches; preserve exact landmark labels on idx
    full_lbl = _assign_nearest_centroids_chunked(X, centroids)
    full_lbl[idx] = lbl_land_mapped
    return full_lbl, rel


def _fit_kmeans_unknownk_subsampled_sil(
    X: np.ndarray,
    seed: int,
    k_max: int = 10,
    sample_size: int = SIL_SUBSAMPLE_N,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run full-N KMeans across K=2..k_max using 2,000-sample Silhouette so O(n^2) pdist is avoided."""
    n = int(X.shape[0])
    hi = min(k_max, max(2, n - 1))
    best_k, best_s, best_lbl = 2, -2.0, None
    for k in range(2, hi + 1):
        lbl = KMeans(n_clusters=k, n_init=8, random_state=seed).fit_predict(X).astype(int)
        if len(np.unique(lbl)) >= 2:
            sc = float(silhouette_score(X, lbl, sample_size=min(sample_size, n), random_state=seed))
            if sc > best_s:
                best_s, best_k, best_lbl = sc, k, lbl
    if best_lbl is None:
        best_lbl = KMeans(n_clusters=2, n_init=8, random_state=seed).fit_predict(X).astype(int)
    return best_lbl, {"n_clusters_found": int(len(np.unique(best_lbl))), "noise_frac": 0.0, "sil_sample_size": min(sample_size, n)}


def _fit_cohirf_unknownk_subsampled_sil(
    X: np.ndarray,
    seed: int,
    sample_size: int = SIL_SUBSAMPLE_N,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run full-N CoHiRF contraction, choosing K via 2,000-sample Silhouette if contracted reps stay > 2,000."""
    n, p = X.shape
    rng = np.random.default_rng(seed)
    q_feats = max(1, min(p, max(2, int(round(np.sqrt(p))))))
    stop_k = max(2, min(8, n // 4))
    n_rep, n_base, max_lvl = 8, 5, 6

    X_active = X
    sample_to_rep = np.arange(n, dtype=int)
    levels = 0
    for _ in range(max_lvl):
        m = X_active.shape[0]
        if m <= stop_k:
            break
        c_base = min(max(n_base, stop_k), max(2, m - 1))
        P = np.zeros((m, n_rep), dtype=int)
        for r in range(n_rep):
            f_idx = rng.choice(p, size=q_feats, replace=False) if q_feats < p else np.arange(p)
            sd_r = int(rng.integers(0, 1_000_000_000))
            P[:, r] = KMeans(n_clusters=c_base, n_init=3, max_iter=80, random_state=sd_r).fit_predict(X_active[:, f_idx])

        _, inv, counts = np.unique(P, axis=0, return_inverse=True, return_counts=True)
        n_groups = len(counts)
        if n_groups >= m and n_rep > 2:
            half = max(2, n_rep // 2)
            _, inv, counts = np.unique(P[:, :half], axis=0, return_inverse=True, return_counts=True)
            n_groups = len(counts)
        if n_groups >= m or n_groups < stop_k:
            break
        new_reps = np.vstack([X_active[inv == g].mean(axis=0) for g in range(n_groups)])
        sample_to_rep = inv[sample_to_rep]
        X_active = new_reps
        levels += 1

    m_final = X_active.shape[0]
    if m_final <= 2:
        rep_lbl = np.arange(m_final, dtype=int)
    elif m_final <= sample_size:
        hi_k = min(10, m_final - 1)
        best_k, best_s, rep_lbl = 2, -2.0, None
        for c in range(2, hi_k + 1):
            cand = AgglomerativeClustering(n_clusters=c, linkage="ward").fit_predict(X_active)
            if len(np.unique(cand)) >= 2:
                sc = float(silhouette_score(X_active, cand))
                if sc > best_s:
                    best_s, best_k, rep_lbl = sc, c, cand
        if rep_lbl is None:
            rep_lbl = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(X_active)
    else:
        hi_k = min(10, m_final - 1)
        best_k, best_s, rep_lbl = 2, -2.0, None
        for c in range(2, hi_k + 1):
            cand = KMeans(n_clusters=c, n_init=5, random_state=seed + c).fit_predict(X_active)
            if len(np.unique(cand)) >= 2:
                sc = float(silhouette_score(X_active, cand, sample_size=sample_size, random_state=seed))
                if sc > best_s:
                    best_s, best_k, rep_lbl = sc, c, cand
        if rep_lbl is None:
            rep_lbl = KMeans(n_clusters=2, n_init=5, random_state=seed).fit_predict(X_active)

    full_lbl = rep_lbl[sample_to_rep].astype(int)
    return full_lbl, {"n_levels": levels, "n_final_reps": int(m_final), "n_clusters_found": int(len(np.unique(full_lbl))), "noise_frac": 0.0}


def _fit_and_score_in_process(
    X: np.ndarray,
    y: np.ndarray,
    k_true: int,
    method_name: str,
    k_mode: str,
    seed: int,
) -> Dict[str, Any]:
    n = int(X.shape[0])
    n_arg: Optional[int] = int(k_true) if k_mode == "fixed_k" else None
    use_landmark = should_use_landmark(n, method_name)
    landmark_m = int(min(LANDMARK_M, n)) if use_landmark else 0

    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        if use_landmark:
            lbl, rel = _fit_landmark_wrapper(X, method_name, n_arg, seed, m=LANDMARK_M)
        elif k_mode == "unknown_k" and n > LANDMARK_THRESHOLD_N and method_name == "kmeans":
            lbl, rel = _fit_kmeans_unknownk_subsampled_sil(X, seed=seed)
        elif k_mode == "unknown_k" and n > LANDMARK_THRESHOLD_N and method_name == "cohirf":
            lbl, rel = _fit_cohirf_unknownk_subsampled_sil(X, seed=seed)
        else:
            model = build_method(method_name)
            model.fit(X, n_clusters=n_arg, seed=seed)
            lbl = np.asarray(model.predict_labels(), dtype=int)
            rel = model.get_reliability() if hasattr(model, "get_reliability") else {}

        elapsed = float(time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = float(peak_bytes / (1024.0**2))

        noise_frac = float(rel.get("noise_frac", 0.0))
        k_hat = int(len(np.unique(lbl)))

        if method_name == "hdbscan" and (noise_frac >= 0.999 or int(rel.get("n_clusters_raw", k_hat)) == 0):
            return {
                "used_landmark_wrapper": use_landmark,
                "landmark_m": landmark_m,
                "status": "all_noise",
                "error_msg": "HDBSCAN classified all samples as noise (-1)",
                "k_hat": 0,
                "k_abs_err": float(k_true),
                "ari": 0.0,
                "nmi": 0.0,
                "noise_frac": noise_frac,
                "runtime_sec": elapsed,
                "peak_mem_mb": peak_mb,
            }

        ari = float(adjusted_rand_score(y, lbl))
        nmi = float(normalized_mutual_info_score(y, lbl))
        return {
            "used_landmark_wrapper": use_landmark,
            "landmark_m": landmark_m,
            "status": "ok",
            "error_msg": "",
            "k_hat": k_hat,
            "k_abs_err": float(abs(k_hat - k_true)),
            "ari": ari,
            "nmi": nmi,
            "noise_frac": noise_frac,
            "runtime_sec": elapsed,
            "peak_mem_mb": peak_mb,
        }
    except MemoryError as me:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        return {
            "used_landmark_wrapper": use_landmark,
            "landmark_m": landmark_m,
            "status": "memory_limit",
            "error_msg": f"MemoryError: {str(me)[:180]}",
            "k_hat": np.nan,
            "k_abs_err": np.nan,
            "ari": np.nan,
            "nmi": np.nan,
            "noise_frac": np.nan,
            "runtime_sec": float(time.perf_counter() - t0),
            "peak_mem_mb": np.nan,
        }
    except Exception as exc:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        return {
            "used_landmark_wrapper": use_landmark,
            "landmark_m": landmark_m,
            "status": "error",
            "error_msg": f"{type(exc).__name__}: {str(exc)[:180]}",
            "k_hat": np.nan,
            "k_abs_err": np.nan,
            "ari": np.nan,
            "nmi": np.nan,
            "noise_frac": np.nan,
            "runtime_sec": float(time.perf_counter() - t0),
            "peak_mem_mb": np.nan,
        }


def run_single_subprocess(
    ds_id: str,
    method_name: str,
    k_mode: str,
    seed: int,
    n_samples: int,
    timeout_sec: int = 600,
    rss_limit_mb: float = 5400.0,
) -> Dict[str, Any]:
    """Run one heavy task in an isolated child Python process with timeout and RSS watchdog."""
    use_landmark = should_use_landmark(n_samples, method_name)
    landmark_m = int(min(LANDMARK_M, n_samples)) if use_landmark else 0
    cmd = [
        sys.executable,
        __file__,
        "--worker-single",
        "--dataset", ds_id,
        "--method", method_name,
        "--k-mode", k_mode,
        "--seed", str(seed),
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p_ps = psutil.Process(proc.pid)
    peak_rss_mb = 0.0
    try:
        while proc.poll() is None:
            try:
                rss = p_ps.memory_info().rss / (1024.0**2)
                if rss > peak_rss_mb:
                    peak_rss_mb = rss
                if rss > rss_limit_mb:
                    proc.kill()
                    proc.wait(timeout=5)
                    return {
                        "used_landmark_wrapper": use_landmark,
                        "landmark_m": landmark_m,
                        "status": "memory_limit",
                        "error_msg": f"Child RSS {rss:.0f} MB exceeded {rss_limit_mb:.0f} MB watchdog",
                        "k_hat": np.nan,
                        "k_abs_err": np.nan,
                        "ari": np.nan,
                        "nmi": np.nan,
                        "noise_frac": np.nan,
                        "runtime_sec": float(time.perf_counter() - t0),
                        "peak_mem_mb": round(peak_rss_mb, 2),
                    }
            except psutil.NoSuchProcess:
                break
            if (time.perf_counter() - t0) > timeout_sec:
                proc.kill()
                proc.wait(timeout=5)
                return {
                    "used_landmark_wrapper": use_landmark,
                    "landmark_m": landmark_m,
                    "status": "timeout",
                    "error_msg": f"Exceeded {timeout_sec}s per-run wall-clock limit",
                    "k_hat": np.nan,
                    "k_abs_err": np.nan,
                    "ari": np.nan,
                    "nmi": np.nan,
                    "noise_frac": np.nan,
                    "runtime_sec": float(time.perf_counter() - t0),
                    "peak_mem_mb": round(peak_rss_mb, 2),
                }
            time.sleep(0.25)

        out, err = proc.communicate(timeout=5)
        for line in reversed(out.splitlines()):
            if line.startswith("RESULT_JSON:"):
                res = json.loads(line[len("RESULT_JSON:") :])
                if peak_rss_mb > 0 and (res.get("peak_mem_mb") is None or np.isnan(res.get("peak_mem_mb", np.nan))):
                    res["peak_mem_mb"] = round(peak_rss_mb, 2)
                elif peak_rss_mb > 0:
                    res["peak_mem_mb"] = round(max(float(res["peak_mem_mb"]), peak_rss_mb), 2)
                return res
        return {
            "used_landmark_wrapper": use_landmark,
            "landmark_m": landmark_m,
            "status": "error",
            "error_msg": f"Subprocess rc={proc.returncode}: {(err or out).strip()[:180]}",
            "k_hat": np.nan,
            "k_abs_err": np.nan,
            "ari": np.nan,
            "nmi": np.nan,
            "noise_frac": np.nan,
            "runtime_sec": float(time.perf_counter() - t0),
            "peak_mem_mb": round(peak_rss_mb, 2),
        }
    finally:
        if proc.poll() is None:
            proc.kill()


def _worker_single_entry(ds_id: str, method_name: str, k_mode: str, seed: int) -> None:
    X_raw, y_raw, _ = load_dataset(ds_id)
    y = np.asarray(y_raw, dtype=int)
    k_true = int(len(np.unique(y)))
    X = preprocess_features(X_raw)
    p_clean = int(X.shape[1])
    del X_raw
    gc.collect()
    res = _fit_and_score_in_process(X, y, k_true, method_name, k_mode, seed)
    res["n_features_clean"] = p_clean
    print("RESULT_JSON:" + json.dumps(res), flush=True)


def run_normal_dataset_seed(task: Tuple[str, str, str, int]) -> List[Dict[str, Any]]:
    """Worker entry for normal cohorts (n <= 3,000, <1,700 batch) running exact models."""
    ds_id, source, kind, seed = task
    X_raw, y_raw, _ = load_dataset(ds_id)
    y = np.asarray(y_raw, dtype=int)
    n, p_raw = int(X_raw.shape[0]), int(X_raw.shape[1])
    k_true = int(len(np.unique(y)))
    X = preprocess_features(X_raw)
    p_clean = int(X.shape[1])
    subgroup = classify_dataset(ds_id, kind, n, p_clean)
    del X_raw
    gc.collect()

    rows: List[Dict[str, Any]] = []
    for method_name, family, supports_unk in ALL_METHODS:
        modes = ("fixed_k", "unknown_k") if supports_unk else ("fixed_k",)
        for k_mode in modes:
            res = _fit_and_score_in_process(X, y, k_true, method_name, k_mode, seed)
            rows.append({
                "dataset": ds_id,
                "source": source,
                "kind": kind,
                "subgroup": subgroup,
                "n_samples": n,
                "n_features_raw": p_raw,
                "n_features_clean": p_clean,
                "k_true": k_true,
                "k_mode": k_mode,
                "seed": seed,
                "method": method_name,
                "family": family,
                **res,
            })
    return rows


def run_heavy_dataset(
    ds_meta: Tuple[str, str, str, int, int, int],
    seeds: List[int],
    existing_keys: set[Tuple[str, str, int, str]],
    timeout_sec: int = 720,
    hdbscan_timeout: int = 240,
) -> List[Dict[str, Any]]:
    """Run heavy cohorts sequentially via subprocesses using Landmark for O(n^2) when n > 3,000."""
    ds_id, source, kind, n, p_raw, k_true = ds_meta
    p_clean = p_raw
    subgroup = classify_dataset(ds_id, kind, n, p_clean)

    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        seed_rows: List[Dict[str, Any]] = []
        for method_name, family, supports_unk in ALL_METHODS:
            modes = ("fixed_k", "unknown_k") if supports_unk else ("fixed_k",)
            for k_mode in modes:
                if (ds_id, k_mode, seed, method_name) in existing_keys:
                    continue
                tmo = hdbscan_timeout if (method_name == "hdbscan" and n >= 50000) else timeout_sec
                res = run_single_subprocess(ds_id, method_name, k_mode, seed, n_samples=n, timeout_sec=tmo)
                p_clean_row = int(res.pop("n_features_clean", p_clean))
                row = {
                    "dataset": ds_id,
                    "source": source,
                    "kind": kind,
                    "subgroup": subgroup,
                    "n_samples": n,
                    "n_features_raw": p_raw,
                    "n_features_clean": p_clean_row,
                    "k_true": k_true,
                    "k_mode": k_mode,
                    "seed": seed,
                    "method": method_name,
                    "family": family,
                    **res,
                }
                seed_rows.append(row)
                rows.append(row)
                print(
                    f"  [Heavy {ds_id}] seed={seed} {method_name:18s} {k_mode:9s} "
                    f"lm={res['used_landmark_wrapper']} -> {res['status']} ({res['runtime_sec']:.1f}s, ARI={res['ari']})",
                    flush=True,
                )
        append_rows_csv(seed_rows)
        for r in seed_rows:
            existing_keys.add((r["dataset"], r["k_mode"], r["seed"], r["method"]))
    return rows


def append_rows_csv(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame(rows)
    for col in CANONICAL_COLUMNS:
        if col not in df_new.columns:
            df_new[col] = np.nan
    df_new = df_new[CANONICAL_COLUMNS]
    header = not RAW_CSV_PATH.exists() or RAW_CSV_PATH.stat().st_size == 0
    df_new.to_csv(RAW_CSV_PATH, mode="a", header=header, index=False)


def prepare_upgrade_existing_csv() -> set[Tuple[str, str, int, str]]:
    """Keep all completed exact runs; schedule re-runs for (1) n>3000 quadratic methods under Landmark,
    (2) any previously timed-out or memory_limit rows (e.g. digits_10c safe_hc, large-N gmm/kmeans/cohirf unknown_k).
    """
    if not RAW_CSV_PATH.exists() or RAW_CSV_PATH.stat().st_size == 0:
        return set()

    df = pd.read_csv(RAW_CSV_PATH)
    if "used_landmark_wrapper" not in df.columns:
        df["used_landmark_wrapper"] = False
    if "landmark_m" not in df.columns:
        df["landmark_m"] = 0

    rerun_mask = df["status"].isin(["memory_limit", "timeout", "error"])
    lm_mask = df.apply(lambda r: should_use_landmark(int(r["n_samples"]), str(r["method"])) and (not bool(r["used_landmark_wrapper"])), axis=1)
    drop_mask = rerun_mask | lm_mask

    kept = df.loc[~drop_mask].copy()
    kept["used_landmark_wrapper"] = kept["used_landmark_wrapper"].fillna(False).astype(bool)
    kept["landmark_m"] = kept["landmark_m"].fillna(0).astype(int)
    kept = kept[CANONICAL_COLUMNS]
    kept.to_csv(RAW_CSV_PATH, index=False)
    print(f"[Upgrade] Preserved {len(kept)} existing valid rows; cleared {int(drop_mask.sum())} rows for exact-timeout / Landmark rerun.", flush=True)

    existing_keys: set[Tuple[str, str, int, str]] = set()
    for row in kept[["dataset", "k_mode", "seed", "method"]].itertuples(index=False):
        existing_keys.add((str(row[0]), str(row[1]), int(row[2]), str(row[3])))
    return existing_keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-single", action="store_true")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--method", type=str, default="")
    parser.add_argument("--k-mode", type=str, default="fixed_k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normal-seeds", type=int, default=3)
    parser.add_argument("--large-seeds", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=720)
    parser.add_argument("--hdbscan-timeout", type=int, default=240)
    parser.add_argument("--upgrade-landmark", action="store_true")
    args = parser.parse_args()

    if args.worker_single:
        _worker_single_entry(args.dataset, args.method, args.k_mode, args.seed)
        return

    telemetry = collect_telemetry()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TELEMETRY_PATH.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print("[Telemetry]", json.dumps(telemetry, indent=2), flush=True)

    ls = list_datasets()
    man = get_manifest()
    all_meta: List[Tuple[str, str, str, int, int, int]] = []
    for ds_id in ls["cohorts"]:
        m = man[ds_id]
        all_meta.append((ds_id, str(m["source"]), "real", int(m["n_samples"]), int(m["n_features"]), int(m["k_true"])))
    for ds_id in ls["synthetic"]:
        _, y_s, m = load_dataset(ds_id)
        all_meta.append((ds_id, str(m["source"]), "synthetic", int(m["n_samples"]), int(m["n_features"]), int(len(np.unique(y_s)))))

    assert len(all_meta) == 60, f"Expected 60 datasets, got {len(all_meta)}"

    if args.upgrade_landmark:
        existing_keys = prepare_upgrade_existing_csv()
    else:
        existing_keys = set()
        if RAW_CSV_PATH.exists() and RAW_CSV_PATH.stat().st_size > 0:
            df_ex = pd.read_csv(RAW_CSV_PATH)
            for row in df_ex[["dataset", "k_mode", "seed", "method"]].itertuples(index=False):
                existing_keys.add((str(row[0]), str(row[1]), int(row[2]), str(row[3])))
            print(f"[Resume] Found {len(existing_keys)} completed rows in {RAW_CSV_PATH}", flush=True)

    normal_seeds = [42 + i for i in range(args.normal_seeds)]
    large_seeds = [42 + i for i in range(args.large_seeds)]

    normal_ds = [m for m in all_meta if m[3] < 1700]
    heavy_ds = [m for m in all_meta if m[3] >= 1700]

    normal_tasks: List[Tuple[str, str, str, int]] = []
    expected_per_seed = sum(2 if unk else 1 for _, _, unk in ALL_METHODS)
    for ds_id, source, kind, _, _, _ in sorted(normal_ds, key=lambda x: x[3]):
        for sd in normal_seeds:
            have = sum(
                1
                for mname, _, unk in ALL_METHODS
                for km in (("fixed_k", "unknown_k") if unk else ("fixed_k",))
                if (ds_id, km, sd, mname) in existing_keys
            )
            if have < expected_per_seed:
                normal_tasks.append((ds_id, source, kind, sd))

    workers = int(telemetry["workers_normal"])
    print(
        f"[Plan] Normal datasets (<1700): {len(normal_ds)} ({len(normal_tasks)} pending tasks, workers={workers}); "
        f"Heavy datasets (>=1700): {len(heavy_ds)} (sequential subprocesses, Landmark activated strictly for n>{LANDMARK_THRESHOLD_N}, seeds={large_seeds})",
        flush=True,
    )

    t_start = time.perf_counter()
    if normal_tasks:
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(run_normal_dataset_seed, t): t for t in normal_tasks}
            for fut in as_completed(fut_map):
                task = fut_map[fut]
                rows = fut.result()
                new_rows = [r for r in rows if (r["dataset"], r["k_mode"], r["seed"], r["method"]) not in existing_keys]
                append_rows_csv(new_rows)
                for r in new_rows:
                    existing_keys.add((r["dataset"], r["k_mode"], r["seed"], r["method"]))
                done_cnt += 1
                print(
                    f"[Normal {done_cnt}/{len(normal_tasks)}] {task[0]:22s} seed={task[3]} ({len(new_rows)} rows, elapsed={time.perf_counter()-t_start:.1f}s)",
                    flush=True,
                )

    for ds_meta in sorted(heavy_ds, key=lambda x: x[3]):
        run_heavy_dataset(
            ds_meta,
            large_seeds,
            existing_keys,
            timeout_sec=args.timeout,
            hdbscan_timeout=args.hdbscan_timeout,
        )

    df_all = pd.read_csv(RAW_CSV_PATH)
    df_all = df_all.drop_duplicates(subset=["dataset", "k_mode", "seed", "method"], keep="last")
    df_all = df_all[CANONICAL_COLUMNS].sort_values(["dataset", "k_mode", "seed", "method"]).reset_index(drop=True)
    df_all.to_csv(RAW_CSV_PATH, index=False)
    print(f"[Done] Total rows in {RAW_CSV_PATH}: {len(df_all)} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
