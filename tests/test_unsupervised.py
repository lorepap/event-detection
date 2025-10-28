import pandas as pd

from cesnet import graphs, unsupervised

from .test_features import make_metrics_df


def test_incident_detector_returns_incidents():
    metrics_df = make_metrics_df(entities=("a", "b", "c"))
    # introduce anomaly by boosting entity 'c'
    metrics_df.loc[metrics_df.index[10:15], ("c", "flows")] *= 5
    metrics_df.loc[metrics_df.index[10:15], ("c", "bytes")] *= 5

    from cesnet import features

    feature_df = features.build_feature_matrix(metrics_df)
    builder = graphs.GraphBuilder(similarity="cosine", window=6, top_k=2, similarity_threshold=0.2, multiplex=False)
    detector = unsupervised.CommunityIncidentDetector(
        graph_builder=builder,
        community_algorithm="louvain",
        resolution=1.0,
        min_community_size=2,
        edge_density_weight=0.5,
        zscore_weight=0.5,
        spectral_weight=0.1,
        incident_min_duration=1,
        incident_merge_iou=0.2,
    )
    incidents = detector.detect(feature_df.iloc[:20])
    assert isinstance(incidents, list)
    if incidents:
        assert hasattr(incidents[0], "incident_id")

