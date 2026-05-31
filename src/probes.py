"""Layerwise probe helpers for latent shortcut analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ProbeResult:
    """Metrics for one layerwise probe."""

    layer: int
    auc: float | None
    f1: float | None
    accuracy: float | None
    n_examples: int


def make_binary_condition_frame(
    metadata: pd.DataFrame,
    condition_a: str,
    condition_b: str,
    *,
    subset_mask: Iterable[bool] | None = None,
) -> pd.DataFrame:
    """Filter metadata to two conditions and add binary labels."""
    frame = metadata[metadata["condition"].isin([condition_a, condition_b])].copy()
    if subset_mask is not None:
        mask = pd.Series(list(subset_mask), index=metadata.index)
        frame = frame.loc[mask.loc[frame.index].to_numpy()]
    frame["label"] = (frame["condition"] == condition_b).astype(int)
    return frame


def train_probe_once(
    x: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int = 0,
) -> tuple[float | None, float | None, float | None]:
    """Train/evaluate a logistic probe with a small-data fallback."""
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 2:
        raise ValueError("x must be a 2D feature matrix.")
    if len(np.unique(y)) < 2 or len(y) < 4:
        return None, None, None

    min_class = int(np.bincount(y.astype(int)).min())
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
    )

    if min_class >= 3 and len(y) >= 12:
        n_splits = min(5, min_class)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        aucs: list[float] = []
        f1s: list[float] = []
        accuracies: list[float] = []
        for train_idx, test_idx in splitter.split(x, y):
            model.fit(x[train_idx], y[train_idx])
            probs = model.predict_proba(x[test_idx])[:, 1]
            preds = (probs >= 0.5).astype(int)
            aucs.append(roc_auc_score(y[test_idx], probs))
            f1s.append(f1_score(y[test_idx], preds, zero_division=0))
            accuracies.append(accuracy_score(y[test_idx], preds))
        return float(np.mean(aucs)), float(np.mean(f1s)), float(np.mean(accuracies))

    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.35,
        stratify=y,
        random_state=random_state,
    )
    model.fit(x[train_idx], y[train_idx])
    probs = model.predict_proba(x[test_idx])[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y[test_idx], probs) if len(np.unique(y[test_idx])) == 2 else None
    return (
        float(auc) if auc is not None else None,
        float(f1_score(y[test_idx], preds, zero_division=0)),
        float(accuracy_score(y[test_idx], preds)),
    )


def run_layerwise_probes(
    features: np.ndarray,
    labels: Iterable[int],
    *,
    random_state: int = 0,
) -> pd.DataFrame:
    """Run a binary probe independently for each layer.

    `features` must be shaped `(n_examples, n_layers, hidden_size)`.
    """
    features = np.asarray(features)
    labels_array = np.asarray(list(labels)).astype(int)
    if features.ndim != 3:
        raise ValueError("features must have shape (n_examples, n_layers, hidden_size).")
    if features.shape[0] != labels_array.shape[0]:
        raise ValueError("features and labels have different example counts.")

    records: list[dict[str, object]] = []
    for layer in range(features.shape[1]):
        auc, f1, accuracy = train_probe_once(features[:, layer, :], labels_array, random_state=random_state)
        records.append(
            {
                "layer": layer,
                "auc_probe": auc,
                "f1": f1,
                "accuracy": accuracy,
                "n_examples": len(labels_array),
            }
        )
    return pd.DataFrame.from_records(records)


def add_lsi(probe_results: pd.DataFrame, shuffled_results: pd.DataFrame) -> pd.DataFrame:
    """Add Latent Shortcut Index = AUC_probe - AUC_shuffled_control."""
    merged = probe_results.merge(
        shuffled_results[["layer", "auc_probe"]].rename(columns={"auc_probe": "auc_shuffled_control"}),
        on="layer",
        how="left",
    )
    merged["lsi"] = merged["auc_probe"] - merged["auc_shuffled_control"]
    return merged

