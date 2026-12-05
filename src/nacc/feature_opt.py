"""GA, PSO, Hybrid GA-PSO, and filter feature optimization under repeated perturbations."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.nacc.base_clustering import compute_divi_feature_gates
from src.utils import sanitize_input


def evaluate_feature_objective(
    X_sub: np.ndarray,
    weights: np.ndarray,
    n_clusters: int,
    perturbed_views: list[np.ndarray],
    clean_labels: np.ndarray,
    lambdas: Tuple[float, float, float, float] = (0.40, 0.25, 0.25, 0.10),
) -> Tuple[float, Dict[str, float]]:
    """Evaluate NACC robustness objective:

        F(W) = l1*Stability + l2*Separation - l3*NoiseSensitivity - l4*FeatureComplexity
    """
    w = np.clip(weights, 0.0, 1.0)
    if float(w.sum()) < 1e-8:
        return -1.0, {"stability": 0.0, "separation": 0.0, "noise_sensitivity": 1.0, "complexity": 0.0}

    Xw = X_sub * w[None, :]
    n = Xw.shape[0]
    if n > 120:
        # Subsample deterministically for fast inner metaheuristic fitness evaluation
        idx = np.linspace(0, n - 1, 120, dtype=int)
        Xw_eval = Xw[idx]
        pert_eval = [Xp[idx] * w[None, :] for Xp in perturbed_views]
    else:
        Xw_eval = Xw
        pert_eval = [Xp * w[None, :] for Xp in perturbed_views]

    k = min(max(2, n_clusters), Xw_eval.shape[0] - 1)

    km_clean = KMeans(n_clusters=k, n_init=1, max_iter=30, random_state=0).fit(Xw_eval)
    lbl_w_clean = km_clean.labels_

    if len(np.unique(lbl_w_clean)) >= 2:
        sil = float(silhouette_score(Xw_eval, lbl_w_clean))
        separation = 0.5 * (sil + 1.0)
    else:
        separation = 0.0

    pert_labels = []
    sens_list = []
    for Xpw in pert_eval:
        km_p = KMeans(n_clusters=k, n_init=1, max_iter=30, random_state=1).fit(Xpw)
        lbl_p = km_p.labels_
        pert_labels.append(lbl_p)
        ari_drift = max(0.0, float(adjusted_rand_score(lbl_w_clean, lbl_p)))
        sens_list.append(1.0 - ari_drift)

    # Pairwise stability across perturbed views
    stabs = []
    for i in range(len(pert_labels)):
        for j in range(i + 1, len(pert_labels)):
            stabs.append(max(0.0, float(adjusted_rand_score(pert_labels[i], pert_labels[j]))))
    stability = float(np.mean(stabs)) if stabs else 0.0
    noise_sensitivity = float(np.mean(sens_list)) if sens_list else 1.0
    complexity = float(np.mean(w))

    l1, l2, l3, l4 = lambdas
    score = l1 * stability + l2 * separation - l3 * noise_sensitivity - l4 * complexity
    return float(score), {
        "stability": stability,
        "separation": separation,
        "noise_sensitivity": noise_sensitivity,
        "complexity": complexity,
    }


def optimize_features(
    X: np.ndarray,
    n_clusters: int,
    mode: str = "hybrid",
    seed: int = 42,
    lambdas: Tuple[float, float, float, float] = (0.40, 0.25, 0.25, 0.10),
    pop_size: int = 12,
    n_iters: int = 10,
    n_pert_views: int = 4,
    max_opt_features: int = 300,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Search feature weights W in [0, 1]^p under repeated perturbations.

    Modes: ``'hybrid'`` (GA+PSO), ``'ga'``, ``'pso'``, ``'filter'`` (DIVI-contrast filter).
    For ultra-high-dimensional inputs (p > max_opt_features), pre-screens the top
    ``max_opt_features`` dimensions by DIVI-style contrast/variance before search,
    assigning small background weight (0.05) to excluded dimensions.
    """
    X_clean = sanitize_input(X)
    n, p = X_clean.shape
    rng = np.random.default_rng(seed)

    # Pre-screen if p is very large so metaheuristic search stays fast & tractable
    divi_scores = compute_divi_feature_gates(X_clean)
    if p > max_opt_features:
        var_scores = np.var(X_clean, axis=0)
        combined_rank = divi_scores * (var_scores / (np.max(var_scores) + 1e-8))
        active_idx = np.sort(np.argsort(combined_rank)[::-1][:max_opt_features])
    else:
        active_idx = np.arange(p)

    X_act = X_clean[:, active_idx]
    p_act = len(active_idx)

    if mode == "filter":
        w_full = np.full(p, 0.05, dtype=np.float64)
        w_act = divi_scores[active_idx]
        w_act = w_act / (np.max(w_act) + 1e-8)
        w_full[active_idx] = np.clip(w_act, 0.05, 1.0)
        return w_full, {"mode": "filter", "n_active": int(p_act), "best_score": None}

    # Build repeated perturbed views for F(W)
    perturbed_views = []
    for r in range(n_pert_views):
        Xp = X_act + rng.normal(0.0, 0.15 + 0.05 * r, size=X_act.shape)
        keep = rng.random(p_act) >= 0.15
        if not np.any(keep):
            keep[0] = True
        Xp[:, ~keep] = 0.0
        perturbed_views.append(Xp)

    clean_labels = KMeans(
        n_clusters=min(max(2, n_clusters), n - 1), n_init=3, max_iter=50, random_state=seed
    ).fit_predict(X_act)

    # Initialize population seeded around DIVI prior + uniform random exploration
    pop = rng.uniform(0.1, 1.0, size=(pop_size, p_act))
    pop[0] = np.clip(divi_scores[active_idx], 0.1, 1.0)
    pop[1] = np.ones(p_act)

    vel = rng.normal(0.0, 0.1, size=(pop_size, p_act))
    pbest = pop.copy()
    pbest_fit = np.full(pop_size, -np.inf)
    pbest_comp = [{} for _ in range(pop_size)]

    gbest = pop[0].copy()
    gbest_fit = -np.inf
    gbest_comp: Dict[str, float] = {}
    history = []

    for it in range(n_iters):
        for i in range(pop_size):
            fit, comp = evaluate_feature_objective(
                X_act, pop[i], n_clusters, perturbed_views, clean_labels, lambdas
            )
            if fit > pbest_fit[i]:
                pbest_fit[i] = fit
                pbest[i] = pop[i].copy()
                pbest_comp[i] = comp
            if fit > gbest_fit:
                gbest_fit = fit
                gbest = pop[i].copy()
                gbest_comp = comp

        history.append(float(gbest_fit))

        if mode in ("pso", "hybrid"):
            inertia = 0.7 - 0.3 * (it / max(1, n_iters - 1))
            r1 = rng.random((pop_size, p_act))
            r2 = rng.random((pop_size, p_act))
            vel = inertia * vel + 1.4 * r1 * (pbest - pop) + 1.4 * r2 * (gbest[None, :] - pop)
            vel = np.clip(vel, -0.35, 0.35)
            pop_pso = np.clip(pop + vel, 0.0, 1.0)
        else:
            pop_pso = pop.copy()

        if mode in ("ga", "hybrid"):
            # Elitism + tournament selection + uniform crossover + mutation
            fits = np.array([
                pbest_fit[i] if mode == "hybrid" else evaluate_feature_objective(
                    X_act, pop[i], n_clusters, perturbed_views, clean_labels, lambdas
                )[0]
                for i in range(pop_size)
            ])
            order = np.argsort(fits)[::-1]
            new_pop = np.zeros_like(pop)
            new_pop[0] = gbest.copy()
            start_idx = 1
            if mode == "hybrid":
                # Keep top half PSO-updated, evolve bottom half via GA operators
                half = pop_size // 2
                for j in range(1, half):
                    new_pop[j] = pop_pso[order[j]]
                start_idx = half
            for j in range(start_idx, pop_size):
                a1, a2 = rng.integers(0, pop_size, size=2)
                p1 = pop_pso[a1] if fits[a1] >= fits[a2] else pop_pso[a2]
                b1, b2 = rng.integers(0, pop_size, size=2)
                p2 = pop_pso[b1] if fits[b1] >= fits[b2] else pop_pso[b2]
                mask = rng.random(p_act) < 0.5
                child = np.where(mask, p1, p2)
                mut_mask = rng.random(p_act) < 0.12
                child[mut_mask] = np.clip(child[mut_mask] + rng.normal(0.0, 0.25, size=mut_mask.sum()), 0.0, 1.0)
                new_pop[j] = child
            pop = new_pop
        else:
            pop = pop_pso
            pop[0] = gbest.copy()

    w_full = np.full(p, 0.05 if p > max_opt_features else 0.0, dtype=np.float64)
    w_full[active_idx] = gbest
    return w_full, {
        "mode": mode,
        "n_active": int(p_act),
        "best_score": float(gbest_fit),
        "components": gbest_comp,
        "history": history,
    }
