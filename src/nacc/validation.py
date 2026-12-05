"""Multi-level validation: internal, external, and downstream KNN / RF / SVM probes."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.utils import (
    compute_external_metrics,
    compute_internal_metrics,
    distance_to_medoids_features,
    sanitize_input,
)


def evaluate_downstream_classifiers(
    X: np.ndarray,
    y_true: np.ndarray,
    cluster_labels: np.ndarray,
    feature_weights: Optional[np.ndarray] = None,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Run stratified CV with KNN, Random Forest, and SVM on:
    1) Weighted/selected features X * W
    2) Weighted features augmented with cluster-centroid distance profile.
    """
    X_clean = sanitize_input(X)
    y_true = np.asarray(y_true, dtype=int)
    _, counts = np.unique(y_true, return_counts=True)
    eff_splits = max(2, min(n_splits, int(counts.min())))

    if feature_weights is not None:
        X_feat = X_clean * np.asarray(feature_weights, dtype=np.float64)[None, :]
    else:
        X_feat = X_clean

    dist_feats = distance_to_medoids_features(X_feat, cluster_labels)
    X_aug = np.hstack([X_feat, dist_feats])

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    models = {
        "knn": lambda: KNeighborsClassifier(n_neighbors=min(5, max(1, len(y_true) // eff_splits - 1))),
        "rf": lambda: RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=1),
        "svm": lambda: SVC(kernel="rbf", C=1.0, random_state=seed),
    }

    results: Dict[str, Dict[str, float]] = {}
    for rep_name, X_rep in (("weighted_features", X_feat), ("cluster_augmented", X_aug)):
        for m_name, clf_fn in models.items():
            accs, f1s = [], []
            for tr_idx, te_idx in skf.split(X_rep, y_true):
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_rep[tr_idx])
                X_te = scaler.transform(X_rep[te_idx])
                clf = clf_fn()
                clf.fit(X_tr, y_true[tr_idx])
                preds = clf.predict(X_te)
                accs.append(float(accuracy_score(y_true[te_idx], preds)))
                f1s.append(float(f1_score(y_true[te_idx], preds, average="macro", zero_division=0)))
            results[f"{rep_name}_{m_name}"] = {
                "accuracy": float(np.mean(accs)),
                "macro_f1": float(np.mean(f1s)),
            }
    return results


def validate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    y_true: Optional[np.ndarray] = None,
    feature_weights: Optional[np.ndarray] = None,
    run_downstream: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute complete 3-level validation metrics."""
    X_clean = sanitize_input(X)
    out: Dict[str, Any] = {
        "internal": compute_internal_metrics(X_clean, labels),
    }
    if y_true is not None:
        out["external"] = compute_external_metrics(y_true, labels)
        if run_downstream:
            out["downstream"] = evaluate_downstream_classifiers(
                X_clean, y_true, labels, feature_weights=feature_weights, seed=seed
            )
    return out
