"""
Bipartite graph construction and visualization for event detection.
"""

from __future__ import annotations

import logging
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


def build_bipartite_graph(
    features_df: pd.DataFrame,
    topology: object,
    target_type: str = "server",
    feature: str = "latency",
    aggregation: str = "mean",
) -> nx.Graph:
    """
    Build a bipartite graph: Agents <-> Targets (Servers or Prefixes).
    
    Includes ALL agent-target edges from the topology.
    Edge weights represent z-scores (anomaly magnitude).
    
    Args:
        features_df: DataFrame with columns [timestamp, agent, target, target_type, feature, value].
        topology: NetworkTopology object containing agent-target pairs.
        target_type: "server" or "prefix".
        feature: Feature to use for edge weights (e.g., "latency", "ttl").
        aggregation: How to aggregate over time ("mean", "max", "std").
    
    Returns:
        NetworkX Graph with bipartite structure.
    """
    # Filter by target type and feature
    df = features_df[
        (features_df["target_type"] == target_type) &
        (features_df["feature"] == feature)
    ].copy()
    
    if df.empty:
        LOGGER.warning("No data for target_type=%s, feature=%s", target_type, feature)
        return nx.Graph()
    
    # Aggregate over time
    if aggregation == "mean":
        agg_df = df.groupby(["agent", "target"])["value"].mean().reset_index()
    elif aggregation == "max":
        agg_df = df.groupby(["agent", "target"])["value"].max().reset_index()
    elif aggregation == "std":
        agg_df = df.groupby(["agent", "target"])["value"].std().reset_index()
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    
    # Calculate global mean and std for z-score computation
    global_mean = agg_df["value"].mean()
    global_std = agg_df["value"].std()
    
    # Create a mapping of aggregated values
    value_map = {(row["agent"], row["target"]): row["value"] for _, row in agg_df.iterrows()}
    
    # Create bipartite graph
    graph = nx.Graph()
    
    # Get all agents and targets from topology
    if target_type == "server":
        pairs = topology.agent_server_pairs
        targets = topology.servers
    elif target_type == "prefix":
        pairs = topology.agent_prefix_pairs
        targets = topology.prefixes
    else:
        raise ValueError(f"Unknown target_type: {target_type}")
    
    agents = topology.agents
    
    # Add nodes with bipartite labels
    graph.add_nodes_from(agents, bipartite=0, node_type="agent")
    graph.add_nodes_from(targets, bipartite=1, node_type=target_type)
    
    # Add ALL edges from topology
    for agent, target in pairs:
        # Get the measured value (or use global mean if missing)
        value = value_map.get((agent, target), global_mean)
        
        # Calculate z-score
        z_score = abs(value - global_mean) / (global_std + 1e-6)
        
        # Add edge with z-score as weight
        graph.add_edge(agent, target, weight=z_score, raw_value=value, feature=feature, is_anomalous=(z_score >= 1.5))
    
    # Count anomalous edges
    anomalous_count = sum(1 for _, _, d in graph.edges(data=True) if d.get("is_anomalous", False))
    
    LOGGER.info(
        "Built bipartite graph: %d agents, %d %ss, %d total edges (%d anomalous, mean=%.2f, std=%.2f)",
        len(agents), len(targets), target_type, graph.number_of_edges(), anomalous_count, global_mean, global_std
    )
    
    return graph


def visualize_bipartite_community(
    graph: nx.Graph,
    community: set[str],
    output_path: str,
    title: str = "Detected Community",
) -> None:
    """
    Visualize a bipartite community.
    
    Args:
        graph: Bipartite graph.
        community: Set of nodes in the community.
        output_path: Path to save the image.
        title: Plot title.
    """
    # Extract subgraph
    subgraph = graph.subgraph(community)
    
    # Separate agents and targets
    agents = [n for n, d in subgraph.nodes(data=True) if d.get("bipartite") == 0]
    targets = [n for n, d in subgraph.nodes(data=True) if d.get("bipartite") == 1]
    
    # Layout: agents on left, targets on right
    pos = {}
    for i, agent in enumerate(agents):
        pos[agent] = (0, i)
    for i, target in enumerate(targets):
        pos[target] = (2, i)
    
    # Draw
    plt.figure(figsize=(12, 8))
    
    # Draw nodes
    nx.draw_networkx_nodes(subgraph, pos, nodelist=agents, node_color="lightblue", 
                           node_size=500, label="Agents")
    nx.draw_networkx_nodes(subgraph, pos, nodelist=targets, node_color="lightcoral", 
                           node_size=700, label="Targets")
    
    # Draw edges
    nx.draw_networkx_edges(subgraph, pos, alpha=0.5, width=2)
    
    # Draw labels
    nx.draw_networkx_labels(subgraph, pos, font_size=8)
    
    # Edge labels (weights)
    edge_labels = nx.get_edge_attributes(subgraph, "weight")
    edge_labels = {k: f"{v:.1f}" for k, v in edge_labels.items()}
    nx.draw_networkx_edge_labels(subgraph, pos, edge_labels, font_size=6)
    
    plt.title(title)
    plt.legend()
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    LOGGER.info("Saved community visualization to %s", output_path)
