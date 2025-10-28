"""Evaluation utilities for incident detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from .unsupervised import Incident


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class EvaluationSummary:
    metrics: dict
    precision_recall: pd.DataFrame | None = None
    detection_delays: list[float] | None = None


def compute_classification_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> dict:
    """Compute standard classification metrics given labels and scores."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    preds = (scores >= threshold).astype(int)
    metrics = {
        "f1": f1_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "average_precision": average_precision_score(labels, scores) if len(np.unique(labels)) > 1 else float("nan"),
    }
    return metrics


def compute_detection_delays(detected: Sequence[Incident], truth: pd.DataFrame) -> list[float]:
    """Compute detection delays by matching incidents to the nearest ground-truth interval."""
    delays: list[float] = []
    if truth.empty or not detected:
        return delays
    truth = truth.copy()
    truth["start"] = pd.to_datetime(truth["start"])
    truth["end"] = pd.to_datetime(truth["end"])

    for incident in detected:
        incident_start = pd.to_datetime(incident.start)
        overlaps = truth[
            (truth["start"] <= incident_start) & (truth["end"] >= incident_start)
        ]
        if overlaps.empty:
            # find closest future incident
            future = truth[truth["start"] > incident_start]
            if future.empty:
                continue
            delay = (future["start"].min() - incident_start).total_seconds()
        else:
            delay = 0.0
        delays.append(delay)
    return delays


def compute_coverage(incidents: Sequence[Incident], population_size: int) -> float:
    """Fraction of entities covered by detected incidents."""
    if population_size <= 0:
        return 0.0
    unique_entities = {member for incident in incidents for member in incident.members}
    return len(unique_entities) / population_size


def evaluate_incidents(
    incidents: Sequence[Incident],
    labels: Sequence[int],
    scores: Sequence[float],
    truth_incidents: pd.DataFrame | None = None,
    population_size: int = 0,
    threshold: float = 0.5,
) -> EvaluationSummary:
    """Aggregate evaluation metrics and curves."""
    metrics = compute_classification_metrics(labels, scores, threshold=threshold)
    coverage = compute_coverage(incidents, population_size)
    metrics["coverage"] = coverage

    precision, recall, thresh = precision_recall_curve(labels, scores)
    pr_df = pd.DataFrame({"precision": precision, "recall": recall})

    delays = compute_detection_delays(incidents, truth_incidents) if truth_incidents is not None else None
    if delays is not None:
        metrics["detection_delay_mean"] = float(np.mean(delays)) if delays else float("nan")

    return EvaluationSummary(metrics=metrics, precision_recall=pr_df, detection_delays=delays)

