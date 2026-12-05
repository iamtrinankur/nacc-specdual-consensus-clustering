"""Controlled perturbation operators for NACC robustness & reliability profiling."""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np


PERTURBATION_TYPES = (
    "additive_noise",
    "feature_dropout",
    "sample_resampling",
    "outliers",
    "distribution_shift",
    "batch_effect",
)


def apply_perturbation(
    X: np.ndarray,
    pert_type: str,
    level: float,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Apply a controlled perturbation to standardized data ``X``.

    Parameters
    ----------
    X:
        Input matrix of shape ``(n_samples, n_features)``.
    pert_type:
        One of ``PERTURBATION_TYPES``.
    level:
        Severity in ``[0.0, 1.0]``. ``0.0`` returns an unperturbed copy.
    seed:
        Random seed.

    Returns
    -------
    X_pert:
        Perturbed matrix of shape ``(n_samples, n_features)``. For
        ``sample_resampling``, ``X_pert`` keeps original row indexing while
        ``present_mask`` flags retained samples (and dropped rows are zeroed).
    present_mask:
        Boolean array of shape ``(n_samples,)`` indicating active samples.
    meta:
        Metadata dictionary describing applied perturbation parameters.
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    X_pert = X.copy()
    present_mask = np.ones(n, dtype=bool)
    level = float(np.clip(level, 0.0, 1.0))

    if level <= 0.0 or pert_type == "none":
        return X_pert, present_mask, {"type": pert_type, "level": 0.0}

    col_std = np.std(X, axis=0)
    col_std = np.where(col_std > 1e-8, col_std, 1.0)

    if pert_type == "additive_noise":
        sigma = 2.0 * level  # up to 2.0 SD additive Gaussian noise
        X_pert = X + rng.normal(0.0, sigma, size=(n, p)) * col_std[None, :]
        return X_pert, present_mask, {"type": pert_type, "level": level, "sigma": sigma}

    if pert_type == "feature_dropout":
        drop_prob = min(0.85, 0.75 * level)
        keep = rng.random(p) >= drop_prob
        if not np.any(keep):
            keep[rng.integers(0, p)] = True
        X_pert[:, ~keep] = 0.0
        return X_pert, present_mask, {"type": pert_type, "level": level, "kept_frac": float(keep.mean())}

    if pert_type == "sample_resampling":
        keep_prob = max(0.30, 1.0 - 0.60 * level)
        n_keep = max(4, int(round(n * keep_prob)))
        keep_idx = rng.choice(n, size=min(n, n_keep), replace=False)
        present_mask[:] = False
        present_mask[keep_idx] = True
        X_pert[~present_mask] = 0.0
        return X_pert, present_mask, {"type": pert_type, "level": level, "kept_samples": int(present_mask.sum())}

    if pert_type == "outliers":
        out_frac = min(0.35, 0.30 * level)
        n_out = max(1, int(round(n * out_frac)))
        out_idx = rng.choice(n, size=min(n, n_out), replace=False)
        magnitude = 3.0 + 4.0 * level
        signs = rng.choice([-1.0, 1.0], size=(len(out_idx), p))
        X_pert[out_idx] = X_pert[out_idx] + signs * magnitude * col_std[None, :]
        return X_pert, present_mask, {"type": pert_type, "level": level, "n_outliers": int(len(out_idx))}

    if pert_type == "distribution_shift":
        # Covariate shift on a subset of samples + mild feature-scale drift
        shift_frac = 0.50
        n_shift = max(1, int(round(n * shift_frac)))
        shift_idx = rng.choice(n, size=n_shift, replace=False)
        shift_vec = rng.normal(0.0, 1.8 * level, size=p) * col_std
        scale_vec = 1.0 + rng.uniform(-0.4 * level, 0.8 * level, size=p)
        X_pert[shift_idx] = X_pert[shift_idx] * scale_vec + shift_vec
        return X_pert, present_mask, {"type": pert_type, "level": level, "shifted_samples": int(n_shift)}

    if pert_type == "batch_effect":
        # Two synthetic technical batches with gene-wise additive + multiplicative shifts
        batch = rng.random(n) < 0.5
        b_shift = rng.normal(0.0, 1.6 * level, size=p) * col_std
        b_scale = 1.0 + rng.normal(0.0, 0.35 * level, size=p)
        b_scale = np.clip(b_scale, 0.3, 2.5)
        X_pert[batch] = X_pert[batch] * b_scale + b_shift
        return X_pert, present_mask, {"type": pert_type, "level": level, "batch1_count": int(batch.sum())}

    raise ValueError(f"Unknown perturbation type: {pert_type}")
