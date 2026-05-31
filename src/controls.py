"""Negative-control helpers."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .probes import run_layerwise_probes


def shuffled_labels(labels: Iterable[int], *, random_state: int = 0) -> np.ndarray:
    """Return a reproducible permutation of labels."""
    rng = np.random.default_rng(random_state)
    labels_array = np.asarray(list(labels)).copy()
    rng.shuffle(labels_array)
    return labels_array


def run_shuffled_label_probe(
    features: np.ndarray,
    labels: Iterable[int],
    *,
    random_state: int = 0,
) -> pd.DataFrame:
    """Run the same layerwise probes with shuffled labels."""
    return run_layerwise_probes(features, shuffled_labels(labels, random_state=random_state), random_state=random_state)


def _binary_classifier_metrics(x: np.ndarray, y: np.ndarray, *, random_state: int = 0) -> dict[str, float | None]:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2 or len(y) < 4:
        return {"auc": None, "f1": None, "accuracy": None}
    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.35,
        stratify=y,
        random_state=random_state,
    )
    model = make_pipeline(
        StandardScaler(with_mean=False),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
    )
    model.fit(x[train_idx], y[train_idx])
    probs = model.predict_proba(x[test_idx])[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y[test_idx], probs) if len(np.unique(y[test_idx])) == 2 else None
    return {
        "auc": float(auc) if auc is not None else None,
        "f1": float(f1_score(y[test_idx], preds, zero_division=0)),
        "accuracy": float(accuracy_score(y[test_idx], preds)),
    }


def prompt_length_baseline(
    prompts: Iterable[str],
    labels: Iterable[int],
    *,
    random_state: int = 0,
) -> dict[str, float | None]:
    """Classify condition labels using only prompt character/token counts."""
    prompt_list = [str(prompt) for prompt in prompts]
    x = np.asarray([[len(prompt), len(prompt.split())] for prompt in prompt_list], dtype=float)
    return _binary_classifier_metrics(x, np.asarray(list(labels)), random_state=random_state)


def tfidf_prompt_baseline(
    prompts: Iterable[str],
    labels: Iterable[int],
    *,
    random_state: int = 0,
    max_features: int = 5000,
) -> dict[str, float | None]:
    """Classify condition labels from prompt surface text."""
    prompt_list = [str(prompt) for prompt in prompts]
    y = np.asarray(list(labels)).astype(int)
    if len(np.unique(y)) < 2 or len(y) < 4:
        return {"auc": None, "f1": None, "accuracy": None}

    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.35,
        stratify=y,
        random_state=random_state,
    )
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform([prompt_list[i] for i in train_idx])
    x_test = vectorizer.transform([prompt_list[i] for i in test_idx])
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
    model.fit(x_train, y[train_idx])
    probs = model.predict_proba(x_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    auc = roc_auc_score(y[test_idx], probs) if len(np.unique(y[test_idx])) == 2 else None
    return {
        "auc": float(auc) if auc is not None else None,
        "f1": float(f1_score(y[test_idx], preds, zero_division=0)),
        "accuracy": float(accuracy_score(y[test_idx], preds)),
    }

