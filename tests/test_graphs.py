import pandas as pd

from cesnet import features, graphs

from .test_features import make_metrics_df


def test_graph_builder_creates_edges():
    metrics_df = make_metrics_df()
    feature_df = features.build_feature_matrix(metrics_df)
    builder = graphs.GraphBuilder(similarity="cosine", window=5, top_k=2, similarity_threshold=0.1, multiplex=False)
    snapshots = builder.build_dynamic_graph(feature_df.iloc[:10])
    assert snapshots
    snapshot = snapshots[-1]
    graph = snapshot.graph
    assert graph.number_of_nodes() == len(metrics_df.columns.get_level_values("entity").unique())
    assert all("vector" in graph.nodes[node] for node in graph.nodes)
    # check weights in [0,1]
    if graph.number_of_edges():
        weights = [graph.edges[edge]["weight"] for edge in graph.edges]
        assert all(0.0 <= w <= 1.0 for w in weights)

