"""
Enhanced visualization for bipartite graphs showing full network with events highlighted.
"""

import logging
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

LOGGER = logging.getLogger(__name__)


def visualize_full_bipartite_graph(
    graph: nx.Graph,
    communities: list[set[str]],
    ground_truth_events: list,
    output_path: str,
    title: str = "Bipartite Graph with Detected Events",
) -> None:
    """
    Visualize the full bipartite graph with event communities highlighted.
    
    Args:
        graph: Bipartite graph.
        communities: List of detected communities.
        ground_truth_events: List of ground truth events for comparison.
        output_path: Path to save the image.
        title: Plot title.
    """
    # Separate agents and targets
    agents = [n for n, d in graph.nodes(data=True) if d.get("bipartite") == 0]
    targets = [n for n, d in graph.nodes(data=True) if d.get("bipartite") == 1]
    
    # Layout: Circular clusters around targets
    pos = {}
    
    # Position targets in a circle
    n_targets = len(targets)
    target_radius = 3.0
    for i, target in enumerate(sorted(targets)):
        angle = 2 * np.pi * i / n_targets
        pos[target] = (target_radius * np.cos(angle), target_radius * np.sin(angle))
    
    # Position agents around their connected targets
    agent_positions = {}
    for agent in agents:
        # Find targets this agent connects to
        connected_targets = [n for n in graph.neighbors(agent) if n in targets]
        
        if connected_targets:
            # Calculate centroid of connected targets
            centroid_x = np.mean([pos[t][0] for t in connected_targets])
            centroid_y = np.mean([pos[t][1] for t in connected_targets])
            
            # Add some jitter based on agent index for visual separation
            agent_idx = sorted(agents).index(agent)
            jitter_angle = 2 * np.pi * agent_idx / len(agents)
            jitter_radius = 0.5
            
            pos[agent] = (
                centroid_x + jitter_radius * np.cos(jitter_angle),
                centroid_y + jitter_radius * np.sin(jitter_angle)
            )
        else:
            # Place disconnected agents at origin
            pos[agent] = (0, 0)
    
    # Identify event communities (those matching ground truth)
    event_community_indices = set()
    for comm_idx, community in enumerate(communities):
        for gt_event in ground_truth_events:
            if gt_event.affected_target in community:
                # Check if sufficient agents overlap
                gt_agents = set(gt_event.affected_agents)
                overlap = len(gt_agents & community)
                if overlap >= len(gt_agents) * 0.3:  # 30% overlap
                    event_community_indices.add(comm_idx)
                    break
    
    # Assign colors to communities
    community_colors = {}
    for comm_idx, community in enumerate(communities):
        if comm_idx in event_community_indices:
            community_colors[comm_idx] = f"C{comm_idx % 10}"  # Use distinct colors
        else:
            community_colors[comm_idx] = "lightgray"
    
    # Map nodes to communities
    node_to_community = {}
    for comm_idx, community in enumerate(communities):
        for node in community:
            if node not in node_to_community:  # First community wins
                node_to_community[node] = comm_idx
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 12))
    
    # Draw all nodes
    for agent in agents:
        comm_idx = node_to_community.get(agent, -1)
        
        # Check if this agent is in an event community
        in_event_community = comm_idx in event_community_indices
        
        if in_event_community:
            color = community_colors[comm_idx]
            size = 600
            alpha = 1.0
        else:
            # Normal agent (not in event community)
            color = "lightblue"
            size = 400
            alpha = 0.7
        
        nx.draw_networkx_nodes(
            graph, pos, nodelist=[agent], 
            node_color=color, node_size=size, 
            alpha=alpha, ax=ax, edgecolors='black', linewidths=0.5
        )
    
    for target in targets:
        comm_idx = node_to_community.get(target, -1)
        
        in_event_community = comm_idx in event_community_indices
        
        if in_event_community:
            color = community_colors[comm_idx]
            size = 900
            alpha = 1.0
            shape = "s"  # Square for event targets
        else:
            color = "lightcoral"
            size = 500
            alpha = 0.7
            shape = "o"
        
        nx.draw_networkx_nodes(
            graph, pos, nodelist=[target],
            node_color=color, node_size=size,
            alpha=alpha, node_shape=shape, ax=ax, edgecolors='black', linewidths=1.0
        )
    
    # Draw edges with different styles
    event_edges = []
    normal_edges = []
    anomalous_but_not_event = []
    
    for u, v, data in graph.edges(data=True):
        is_anomalous = data.get("is_anomalous", False)
        comm_idx = node_to_community.get(u, node_to_community.get(v, -1))
        
        if comm_idx in event_community_indices:
            event_edges.append((u, v))
        elif is_anomalous:
            anomalous_but_not_event.append((u, v))
        else:
            normal_edges.append((u, v))
    
    # Draw normal edges (medium gray, thicker for visibility)
    if normal_edges:
        nx.draw_networkx_edges(
            graph, pos, edgelist=normal_edges,
            alpha=0.4, width=1.0, edge_color="gray", ax=ax
        )
    
    # Draw anomalous but non-event edges (medium, orange)
    if anomalous_but_not_event:
        nx.draw_networkx_edges(
            graph, pos, edgelist=anomalous_but_not_event,
            alpha=0.4, width=1.5, edge_color="orange", ax=ax
        )
    
    # Draw event edges (thick, red)
    if event_edges:
        nx.draw_networkx_edges(
            graph, pos, edgelist=event_edges,
            alpha=0.8, width=3, edge_color="red", ax=ax
        )
    
    # Draw labels
    agent_labels = {n: n.replace("agent_", "A") for n in agents}
    target_labels = {n: n.replace("server_", "S").replace("prefix_", "P") for n in targets}
    all_labels = {**agent_labels, **target_labels}
    
    nx.draw_networkx_labels(graph, pos, all_labels, font_size=8, ax=ax)
    
    # Add legend
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    
    legend_elements = [
        Patch(facecolor="lightblue", alpha=0.6, label="Normal Agents"),
        Patch(facecolor="lightcoral", alpha=0.6, label="Normal Targets"),
        Line2D([0], [0], color="gray", linewidth=1.0, alpha=0.4, label="Normal Edges"),
        Line2D([0], [0], color="orange", linewidth=1.5, alpha=0.4, label="Anomalous (Non-Event)"),
        Line2D([0], [0], color="red", linewidth=3, alpha=0.8, label="Event Edges"),
    ]
    
    for comm_idx in event_community_indices:
        legend_elements.append(
            Patch(facecolor=community_colors[comm_idx], label=f"Event Community {comm_idx}")
        )
    
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10)
    
    # Add axis labels
    ax.text(-0.5, -2, "Agents", fontsize=14, fontweight="bold", ha="center")
    ax.text(3, -2, "Targets", fontsize=14, fontweight="bold", ha="center")
    
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.axis("off")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    
    LOGGER.info("Saved full graph visualization to %s", output_path)
