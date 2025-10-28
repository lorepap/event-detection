import pandas as pd

from cesnet import eval as eval_mod
from cesnet.unsupervised import Incident


def test_compute_classification_metrics():
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.2, 0.7, 0.1]
    metrics = eval_mod.compute_classification_metrics(labels, scores)
    assert 0.0 <= metrics["f1"] <= 1.0
    assert metrics["precision"] >= metrics["recall"]


def test_coverage_calculation():
    incident = Incident(
        incident_id="inc",
        start=pd.Timestamp("2024-01-01T00:00:00Z"),
        end=pd.Timestamp("2024-01-01T01:00:00Z"),
        members={"a", "b"},
    )
    incidents = [incident]
    coverage = eval_mod.compute_coverage(incidents, population_size=5)
    assert coverage == 0.4

