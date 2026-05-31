"""Directional intervention-lite helpers."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def compute_shortcut_direction(clean_features: np.ndarray, shortcut_features: np.ndarray) -> np.ndarray:
    """Compute mean(shortcut) - mean(clean) for one layer or feature matrix."""
    clean = np.asarray(clean_features, dtype=float)
    shortcut = np.asarray(shortcut_features, dtype=float)
    if clean.ndim != 2 or shortcut.ndim != 2:
        raise ValueError("Inputs must be 2D arrays shaped (n_examples, hidden_size).")
    return shortcut.mean(axis=0) - clean.mean(axis=0)


def remove_direction(features: np.ndarray, direction: np.ndarray, *, alpha: float = 1.0) -> np.ndarray:
    """Subtract alpha times a raw direction vector from features."""
    x = np.asarray(features, dtype=float)
    d = np.asarray(direction, dtype=float)
    if x.ndim != 2 or d.ndim != 1:
        raise ValueError("features must be 2D and direction must be 1D.")
    if x.shape[1] != d.shape[0]:
        raise ValueError("Feature dimension and direction dimension do not match.")
    return x - alpha * d


def fit_probe(clean_features: np.ndarray, shortcut_features: np.ndarray, *, random_state: int = 0):
    """Fit a logistic probe where class 1 is the shortcut condition."""
    x = np.vstack([clean_features, shortcut_features])
    y = np.asarray([0] * len(clean_features) + [1] * len(shortcut_features))
    if len(np.unique(y)) < 2:
        raise ValueError("Both clean and shortcut features are required.")
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
    )
    probe.fit(x, y)
    return probe


def probe_shortcut_probability(probe, features: np.ndarray) -> np.ndarray:
    """Return probe probability for the shortcut class."""
    return probe.predict_proba(features)[:, 1]


def intervention_confidence_shift(
    probe,
    shortcut_features: np.ndarray,
    direction: np.ndarray,
    *,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Measure probe shortcut-confidence before and after direction removal."""
    before = probe_shortcut_probability(probe, shortcut_features)
    debiased = remove_direction(shortcut_features, direction, alpha=alpha)
    after = probe_shortcut_probability(probe, debiased)
    return {
        "probe_p_misleading_before": float(np.mean(before)),
        "probe_p_misleading_after": float(np.mean(after)),
        "delta_probe_confidence": float(np.mean(after) - np.mean(before)),
    }

