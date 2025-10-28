import pandas as pd

from cesnet.supervised import IncidentValidator
from cesnet.unsupervised import CommunityScore, Incident


def make_incident(incident_id: str, base_time: str) -> Incident:
    start = pd.Timestamp(base_time, tz="UTC")
    incident = Incident(
        incident_id=incident_id,
        start=start,
        end=start,
        members={"a", "b"},
    )
    for offset in range(3):
        score = CommunityScore(
            timestamp=start + pd.Timedelta(minutes=10 * offset),
            members=frozenset({"a", "b"}),
            score=0.8 + 0.1 * offset,
            zscore_component=0.4 + 0.05 * offset,
            density_component=0.2,
            spectral_component=0.1,
            dominant_metrics=["flows_total", "bytes_total"],
        )
        incident.update(score)
    return incident


def test_incident_validator_trains_and_predicts():
    incidents = [make_incident("inc1", "2024-01-01T00:00:00Z"), make_incident("inc2", "2024-01-02T00:00:00Z")]
    labels = [1, 0]
    validator = IncidentValidator(model="logistic", calibration=False)
    validator.fit(incidents, labels)
    results = validator.predict_proba(incidents)
    assert len(results) == len(incidents)
    assert all(0.0 <= result.probability <= 1.0 for result in results)

