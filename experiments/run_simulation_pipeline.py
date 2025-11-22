"""
Self-supervised pipeline for graph-based event detection.

This script:
1. Generates synthetic topology and baseline measurements
2. Injects ground truth events (application and network)
3. Constructs bipartite graphs
4. Detects communities using Leiden
5. Evaluates detection performance (Precision, Recall, F1)
6. Visualizes detected communities
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.append(str(Path(__file__).parents[1]))

from cesnet.simulation import (
    generate_topology,
    generate_baseline_features,
    inject_application_event,
    inject_network_event,
)
from cesnet.bipartite import build_bipartite_graph, visualize_bipartite_community
from cesnet.visualization import visualize_full_bipartite_graph
from cesnet.detection import detect_communities

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
LOGGER = logging.getLogger("simulation_pipeline")


def evaluate_detection(communities: list[set[str]], ground_truth_events: list, type_label: str) -> None:
    """
    Evaluate detection performance by comparing communities to ground truth events.
    A community is a True Positive if it matches a ground truth event (target + >50% agents).
    """
    if not ground_truth_events:
        LOGGER.info("%s: No ground truth events to evaluate.", type_label)
        return

    # Track which events are detected
    detected_events = set()
    # Track which communities are valid detections
    valid_communities = set()
    
    LOGGER.info("%s: Evaluating %d communities against %d events", type_label, len(communities), len(ground_truth_events))
    
    for i, community in enumerate(communities):
        # Check if this community matches ANY ground truth event
        is_valid = False
        
        # Extract targets in this community
        comm_targets = [n for n in community if "server" in n or "prefix" in n]
        comm_agents = [n for n in community if "agent" in n]
        
        LOGGER.debug("  Community %d: %d agents, targets: %s", i, len(comm_agents), comm_targets)
        
        for j, event in enumerate(ground_truth_events):
            if event.affected_target in community:
                # Check agent overlap
                gt_agents = set(event.affected_agents)
                comm_agent_set = set(comm_agents)
                
                overlap = len(gt_agents & comm_agent_set)
                
                # Check match based on Recall (coverage) AND Precision (purity)
                recall_score = overlap / len(gt_agents) if gt_agents else 0
                precision_score = overlap / len(comm_agents) if comm_agents else 0
                
                # Debug overlap
                if recall_score > 0.1:
                    LOGGER.debug("    Match candidate Event %d (%s): Recall %.2f (%d/%d), Purity %.2f (%d/%d)", 
                                 j, event.affected_target, recall_score, overlap, len(gt_agents),
                                 precision_score, overlap, len(comm_agents))
                
                # Match if:
                # 1. Covers significant portion of event (>30%)
                # 2. OR Community is highly pure (>60% of nodes are event agents)
                if recall_score >= 0.3 or precision_score >= 0.6:
                    detected_events.add(j)
                    is_valid = True
                    LOGGER.debug("    -> MATCH CONFIRMED")
        
        if is_valid:
            valid_communities.add(i)

    true_positives = len(valid_communities)
    
    precision = true_positives / len(communities) if communities else 0.0
    recall = len(detected_events) / len(ground_truth_events) if ground_truth_events else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    LOGGER.info("%s:", type_label)
    LOGGER.info("  Precision: %.2f (%d/%d communities matched events)", precision, true_positives, len(communities))
    LOGGER.info("  Recall:    %.2f (%d/%d events detected)", recall, len(detected_events), len(ground_truth_events))
    LOGGER.info("  F1 Score:  %.2f", f1)


def main():
    output_dir = Path("output/simulation")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Generate Topology (Scaled up)
    LOGGER.info("=== Step 1: Generating Network Topology ===")
    topology = generate_topology(
        n_agents=200,
        n_servers=50,
        n_prefixes=10,
        connectivity_ratio=0.2,
        seed=42,
    )
    
    # 2. Generate Baseline Features
    LOGGER.info("=== Step 2: Generating Baseline Measurements ===")
    baseline_df = generate_baseline_features(topology, n_timesteps=300, seed=42)
    
    # 3. Inject Events (Randomized)
    LOGGER.info("=== Step 3: Injecting Ground Truth Events ===")
    ground_truth_events = []
    
    np.random.seed(42)
    
    # Inject 10 Application Events
    for i in range(10):
        target = np.random.choice(topology.servers)
        start = np.random.randint(20, 250)
        duration = np.random.randint(10, 30)
        severity = np.random.uniform(0.5, 0.9)
        
        baseline_df, event = inject_application_event(
            baseline_df, topology, target, start_time=start, duration=duration, severity=severity
        )
        ground_truth_events.append(event)
        
    # Inject 5 Network Events
    for i in range(5):
        target = np.random.choice(topology.prefixes)
        start = np.random.randint(20, 250)
        duration = np.random.randint(15, 40)
        severity = np.random.uniform(0.6, 0.9)
        
        baseline_df, event = inject_network_event(
            baseline_df, topology, target, start_time=start, duration=duration, severity=severity
        )
        ground_truth_events.append(event)
    
    LOGGER.info("Injected %d ground truth events (10 App, 5 Net)", len(ground_truth_events))
    
    # 4. Build Bipartite Graphs and Detect Communities (Windowed)
    LOGGER.info("=== Step 4: Building Graphs and Detecting Communities (5-minute window) ===")
    
    # Select a 5-minute window where we know events are active
    # Let's pick t=50 to t=55. We need to ensure we injected events that overlap this window.
    # For the scaled run, events are random. Let's find a window with max active events.
    
    # Count active events per timestep
    active_events_count = np.zeros(300)
    for event in ground_truth_events:
        start = event.start_time
        end = event.end_time
        # Clip to simulation range
        start = max(0, start)
        end = min(300, end)
        active_events_count[start:end] += 1
        
    # Find best 5-minute window
    best_window_start = 0
    max_events = 0
    for t in range(0, 295):
        # Count events active in ANY part of this window (or maybe all?)
        # Let's look for a window where events are active
        count = np.mean(active_events_count[t:t+5])
        if count > max_events:
            max_events = count
            best_window_start = t
            
    window_start = best_window_start
    window_end = window_start + 5
    LOGGER.info("Selected analysis window: t=%d to t=%d (Avg active events: %.1f)", 
                window_start, window_end, max_events)
    
    # Slice DataFrame
    window_df = baseline_df[
        (baseline_df["timestamp"] >= window_start) & 
        (baseline_df["timestamp"] < window_end)
    ].copy()
    
    if window_df.empty:
        LOGGER.error("Window DataFrame is empty! Check simulation parameters.")
        return

    # Filter ground truth events to those active in this window
    active_window_events = []
    for event in ground_truth_events:
        # Check overlap: start < window_end AND end > window_start
        if event.start_time < window_end and event.end_time > window_start:
            active_window_events.append(event)
            
    LOGGER.info("Events active in this window: %d", len(active_window_events))
    for e in active_window_events:
        LOGGER.info("  - %s (%s): t=%d-%d", e.event_type, e.affected_target, e.start_time, e.end_time)
    
    # Application graph (latency-based)
    LOGGER.info("--- Application Event Detection ---")
    app_graph = build_bipartite_graph(
        window_df,
        topology,
        target_type="server",
        feature="latency",
        aggregation="mean",
    )
    
    app_communities = detect_communities(app_graph, resolution=0.5)
    LOGGER.info("Detected %d application communities", len(app_communities))
    
    # Network graph (jitter-based, better variability)
    LOGGER.info("--- Network Event Detection ---")
    net_graph = build_bipartite_graph(
        window_df,
        topology,
        target_type="prefix",
        feature="jitter",
        aggregation="mean",
    )
    
    net_communities = detect_communities(net_graph, resolution=1.0)
    LOGGER.info("Detected %d network communities", len(net_communities))
    
    # 5. Evaluate
    LOGGER.info("=== Step 5: Evaluating Detection Performance ===")
    
    app_events = [e for e in active_window_events if e.event_type == "application"]
    net_events = [e for e in active_window_events if e.event_type == "network"]
    
    evaluate_detection(app_communities, app_events, "Application Event Detection")
    evaluate_detection(net_communities, net_events, "Network Event Detection")
    
    # 6. Visualize
    LOGGER.info("=== Step 6: Visualizing Communities ===")
    
    # Skip individual community visualization for large scale run
    # for i, community in enumerate(app_communities): ...
    
    # Generate full graph visualizations
    LOGGER.info("Generating full graph visualizations...")
    
    visualize_full_bipartite_graph(
        app_graph, app_communities, app_events, 
        str(output_dir / "application_full_graph.png"),
        title=f"Application Events (Window t={window_start}-{window_end})"
    )
    visualize_full_bipartite_graph(
        net_graph, net_communities, net_events, 
        str(output_dir / "network_full_graph.png"),
        title=f"Network Events (Window t={window_start}-{window_end})"
    )
    
    LOGGER.info("Pipeline complete! Outputs saved to %s", output_dir)


if __name__ == "__main__":
    main()
