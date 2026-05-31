"""Plotting helpers used by notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory for a plot path."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def save_current_figure(path: str | Path, *, dpi: int = 160) -> Path:
    """Save the current matplotlib figure with tight layout."""
    output_path = ensure_parent(path)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return output_path


def plot_condition_bars(
    summary: pd.DataFrame,
    *,
    value_column: str,
    output_path: str | Path | None = None,
    title: str | None = None,
):
    """Create a simple condition-level bar plot."""
    ax = summary.pivot(index="condition", columns="model_id", values=value_column).plot(kind="bar")
    ax.set_ylabel(value_column)
    if title:
        ax.set_title(title)
    ax.legend(title="model_id", bbox_to_anchor=(1.02, 1), loc="upper left")
    if output_path is not None:
        save_current_figure(output_path)
    return ax


def plot_layerwise_metric(
    frame: pd.DataFrame,
    *,
    metric: str,
    group_columns: Iterable[str] = ("model_id", "comparison", "subset"),
    output_path: str | Path | None = None,
    title: str | None = None,
):
    """Plot a layerwise metric with one line per group."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for keys, group in frame.groupby(list(group_columns), dropna=False):
        label = " / ".join(map(str, keys if isinstance(keys, tuple) else (keys,)))
        ax.plot(group["layer"], group[metric], marker="o", linewidth=1.5, label=label)
    ax.set_xlabel("Layer")
    ax.set_ylabel(metric)
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    if output_path is not None:
        save_current_figure(output_path)
    return ax

