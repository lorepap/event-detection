"""Visualization utilities for reports and notebooks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas import IndexSlice

from .unsupervised import Incident


LOGGER = logging.getLogger(__name__)


def plot_timeline(series: pd.Series, incidents: Sequence[Incident], path: Path) -> None:
    """Plot time series with incident intervals shaded."""
    plt.figure(figsize=(12, 4))
    plt.plot(series.index, series.values, label="metric")
    for incident in incidents:
        plt.axvspan(incident.start, incident.end, color="red", alpha=0.2)
    plt.title("Incident Timeline")
    plt.xlabel("Time")
    plt.ylabel(series.name or "value")
    plt.legend()
    _save_current_fig(path)


def plot_precision_recall(pr_df: pd.DataFrame, path: Path) -> None:
    """Plot precision-recall curve."""
    plt.figure(figsize=(6, 5))
    plt.plot(pr_df["recall"], pr_df["precision"], label="PR Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall")
    plt.grid(True, linestyle="--", alpha=0.5)
    _save_current_fig(path)


def plot_latency_histogram(latencies: Sequence[float], target_seconds: float, path: Path) -> None:
    """Plot histogram of detection latencies."""
    plt.figure(figsize=(6, 4))
    plt.hist(latencies, bins=30, alpha=0.7, color="#1f77b4")
    plt.axvline(target_seconds, color="red", linestyle="--", label=f"Target {target_seconds}s")
    plt.xlabel("Latency (seconds)")
    plt.ylabel("Frequency")
    plt.title("Detection Latency Distribution")
    plt.legend()
    _save_current_fig(path)


def plot_community_heatmap(incident: Incident, feature_df: pd.DataFrame, path: Path) -> None:
    """Plot heatmap of dominant metrics for a single incident."""
    members = list(incident.members)
    subset = feature_df.loc[:, IndexSlice[members, :, :]]
    mean_values = subset.mean(axis=0)
    mean_by_metric = mean_values.groupby(level=["metric", "entity"]).mean()
    matrix = mean_by_metric.unstack(level="entity")
    plt.figure(figsize=(10, 6))
    im = plt.imshow(matrix, aspect="auto", cmap="coolwarm")
    plt.colorbar(im, label="Feature value")
    plt.xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    plt.yticks(range(len(matrix.index)), matrix.index)
    plt.title(f"Incident {incident.incident_id} Community Heatmap")
    _save_current_fig(path)


def plot_shap_summary(shap_values: dict, path: Path) -> None:
    """Plot SHAP summary from dictionary output."""
    if not shap_values:
        LOGGER.warning("No SHAP values provided; skipping plot.")
        return
    feature_names = shap_values["feature_names"]
    values = np.asarray(shap_values["values"])
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    plt.figure(figsize=(8, max(4, len(feature_names) * 0.2)))
    plt.barh(range(len(feature_names)), mean_abs[order])
    plt.yticks(range(len(feature_names)), [feature_names[i] for i in order])
    plt.xlabel("Mean |SHAP| value")
    plt.title("Validator Feature Importance (SHAP)")
    plt.gca().invert_yaxis()
    _save_current_fig(path)


def _save_current_fig(path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    LOGGER.info("Saved figure to %s", path)
