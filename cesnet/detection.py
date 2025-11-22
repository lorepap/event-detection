"""
Graph-based incident detection using Leiden community detection.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import igraph as ig
import leidenalg
import networkx as nx
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def build_similarity_graph(
    features_df: pd.DataFrame,
    metric: str = "avg_duration",
    transform: str = "zscore_w12",
    correlation_threshold: float = 0.8,
) -> nx.Graph:
    """
    Build an Agent-Agent similarity graph based on feature correlation.

    Args:
        features_df: DataFrame with MultiIndex columns (entity, metric, transform).
        metric: The feature metric to use for correlation (e.g., 'avg_duration').
        transform: The transformation to use (e.g., 'zscore_w12', 'raw').
        correlation_threshold: Minimum correlation to create an edge.

    Returns:
        NetworkX Graph where nodes are agents and edges represent similarity.
    """
    # Check levels
    if features_df.columns.nlevels != 3:
        # Fallback for 2 levels if encountered
        if metric not in features_df.columns.get_level_values("metric"):
             raise ValueError(f"Metric {metric} not found.")
        metric_df = features_df.xs(metric, level="metric", axis=1)
    else:
        # 3 levels: entity, metric, transform
        # We want to select specific metric and transform for all entities
        try:
            # Select metric first (level 1)
            # resulting columns: (entity, transform)
            subset = features_df.xs(metric, level=1, axis=1)
            # Select transform (level 1 of the subset, which corresponds to level 2 of original)
            # resulting columns: (entity)
            metric_df = subset.xs(transform, level=1, axis=1)
        except KeyError as e:
             raise ValueError(f"Metric {metric} or transform {transform} not found. Levels: {features_df.columns.names}") from e

    # Handle missing values
    metric_df = metric_df.ffill().fillna(0.0)

    # Compute pairwise correlation
    corr_matrix = metric_df.corr(method="pearson")

    # Create graph
    graph = nx.Graph()
    entities = corr_matrix.columns.tolist()
    graph.add_nodes_from(entities)

    # Add edges for correlations above threshold
    np_corr = corr_matrix.to_numpy()
    rows, cols = np.where(np_corr > correlation_threshold)
    
    for r, c in zip(rows, cols):
        if r < c:  # Upper triangle only
            weight = np_corr[r, c]
            graph.add_edge(entities[r], entities[c], weight=weight)

    LOGGER.info(
        "Built similarity graph with %d nodes and %d edges (threshold=%.2f).",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        correlation_threshold,
    )
    return graph


def detect_communities(nx_graph: nx.Graph, resolution: float = 1.0) -> list[set[str]]:
    """
    Detect communities using the Leiden algorithm.

    Args:
        nx_graph: NetworkX graph.
        resolution: Resolution parameter for Leiden (higher = smaller communities).

    Returns:
        List of sets, where each set contains node IDs for a community.
    """
    if nx_graph.number_of_nodes() == 0:
        return []

    # Convert NetworkX to igraph
    node_names = list(nx_graph.nodes())
    node_map = {name: i for i, name in enumerate(node_names)}
    
    ig_graph = ig.Graph()
    ig_graph.add_vertices(len(node_names))
    
    edges = []
    weights = []
    for u, v, data in nx_graph.edges(data=True):
        edges.append((node_map[u], node_map[v]))
        weights.append(data.get("weight", 1.0))
    
    ig_graph.add_edges(edges)
    ig_graph.es["weight"] = weights

    # Run Leiden
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=weights,
        resolution_parameter=resolution
    )

    communities = []
    for part in partition:
        community_nodes = {node_names[i] for i in part}
        if community_nodes:
            communities.append(community_nodes)

    LOGGER.info("Detected %d communities.", len(communities))
    return communities


def classify_event(
    community_nodes: set[str],
    features_df: pd.DataFrame,
    network_features: list[str] = ["avg_ttl", "n_packets", "tcp_udp_ratio_packets"],
    app_features: list[str] = ["avg_duration", "n_bytes", "dir_ratio_bytes"],
    transform: str = "zscore_w12",
    anomaly_threshold: float = 2.0,
) -> dict[str, Any]:
    """
    Classify the event type for a community based on feature anomalies.

    Args:
        community_nodes: Set of entity IDs in the community.
        features_df: DataFrame with MultiIndex columns (entity, metric, transform).
        network_features: List of metrics indicating network events.
        app_features: List of metrics indicating application events.
        transform: The transform to use for anomaly scoring (e.g. 'zscore_w12').
        anomaly_threshold: Threshold to consider a feature 'anomalous'.

    Returns:
        Dictionary with event classification details.
    """
    # Filter for community entities
    # features_df columns: (entity, metric, transform)
    # We want to select entities in community_nodes
    
    # Level 0 is entity
    community_df = features_df.loc[:, features_df.columns.get_level_values("entity").isin(community_nodes)]
    
    if community_df.empty:
        return {"type": "unknown", "confidence": 0.0, "details": "No data"}

    scores = {}
    
    for base_feat in network_features + app_features:
        try:
            if features_df.columns.nlevels == 3:
                # Select metric and transform
                # Use integer levels: 1 for metric, 2 for transform
                data = community_df.xs(base_feat, level=1, axis=1).xs(transform, level=1, axis=1)
            else:
                # Fallback 2 levels
                # Try to find column containing base_feat and transform
                candidates = [c for c in community_df.columns.get_level_values("metric") 
                              if base_feat in c and transform in c]
                if not candidates:
                    scores[base_feat] = 0.0
                    continue
                data = community_df.xs(candidates[0], level="metric", axis=1)
                
            # Mean absolute value (magnitude of anomaly)
            score = data.abs().mean().mean()
            scores[base_feat] = score
        except KeyError:
            scores[base_feat] = 0.0

    # Aggregate scores
    net_score = sum(scores[f] for f in network_features) / len(network_features) if network_features else 0
    app_score = sum(scores[f] for f in app_features) / len(app_features) if app_features else 0

    event_type = "unknown"
    confidence = 0.0
    
    if net_score > anomaly_threshold or app_score > anomaly_threshold:
        if net_score > app_score:
            event_type = "network_event"
            confidence = net_score
        else:
            event_type = "application_event"
            confidence = app_score
    else:
        event_type = "normal"
        confidence = 1.0 - max(net_score, app_score)

    return {
        "type": event_type,
        "confidence": float(confidence),
        "scores": scores,
        "net_avg": float(net_score),
        "app_avg": float(app_score),
        "size": len(community_nodes)
    }
