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
    inject_regional_noise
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


def evaluate_detection(
    communities: list[set[str]], 
    ground_truth_events: list, 
    type_label: str,
    topology: object = None
) -> dict:
    """
    Evaluate detection performance using IoU and Latency.
    """
    if not ground_truth_events:
        LOGGER.info("%s: No ground truth events to evaluate.", type_label)
        return {"precision": 0, "recall": 0, "f1": 0}

    detected_events = set()
    valid_communities = set()
    latencies = []
    ious = []
    
    LOGGER.info("%s: Evaluating %d communities against %d events", type_label, len(communities), len(ground_truth_events))
    
    n_filtered_communities = 0
    
    for i, community in enumerate(communities):
        # Extract targets and agents
        comm_targets = [n for n in community if "server" in n or "prefix" in n]
        comm_agents = [n for n in community if "agent" in n]
        
        n_targets = len(comm_targets)
        n_agents = len(comm_agents)
        
        if n_agents == 0:
            continue
            
        # Filter 1: Target/Agent Ratio (for Application Events mostly)
        ratio = n_targets / n_agents
        if ratio > 0.15:
            LOGGER.debug("  Community %d: Discarding (High Ratio %.3f)", i, ratio)
            continue
            
        # Filter 2: Region Diversity (for Network Events/Regional Noise)
        # Real events should be seen by agents in multiple regions (if topology allows)
        if topology and hasattr(topology, 'agent_to_region'):
            regions = set()
            for agent in comm_agents:
                if agent in topology.agent_to_region:
                    regions.add(topology.agent_to_region[agent])
            
            n_regions = len(regions)
            LOGGER.debug("  Community %d: %d agents, %d targets, %d regions", i, n_agents, n_targets, n_regions)
            
        # Filter 3: Global Noise (Too Large)
            # If a community involves > 50% of all agents, it's likely a global issue/noise
            total_agents = len(topology.agents)
            if n_agents > 0.5 * total_agents:
                LOGGER.debug("    -> Discarding as Global Noise (>50% Agents)")
                continue
            
            # Filter 4: Minimum Size (Too Small)
            if n_agents < 5:
                LOGGER.debug("    -> Discarding as Tiny Noise (<5 Agents)")
                continue
            
            if n_regions < 2:
                LOGGER.debug("    -> Discarding as Regional Noise (Only 1 Region)")
                continue
        else:
            LOGGER.debug("  Community %d: %d agents, %d targets (Ratio: %.3f)", i, n_agents, n_targets, ratio)
            
        n_filtered_communities += 1
        is_valid = False
        comm_agents_set = set(comm_agents)
            
        for j, event in enumerate(ground_truth_events):
            if event.affected_target in community:
                gt_agents = set(event.affected_agents)
                
                # Calculate IoU (Jaccard Index)
                intersection = len(comm_agents_set & gt_agents)
                union = len(comm_agents_set | gt_agents)
                iou = intersection / union if union > 0 else 0
                
                # Stricter Match Criterion: IoU > 0.5
                if iou > 0.5:
                    detected_events.add(j)
                    is_valid = True
                    ious.append(iou)
                    LOGGER.debug("    Match Event %d: IoU=%.2f (Int=%d, Union=%d)", j, iou, intersection, union)
        
        if is_valid:
            valid_communities.add(i)

    true_positives = len(valid_communities)
    # Precision denominator is the number of communities we ACCEPTED as valid candidates
    precision = true_positives / n_filtered_communities if n_filtered_communities > 0 else 0.0
    recall = len(detected_events) / len(ground_truth_events) if ground_truth_events else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    avg_iou = np.mean(ious) if ious else 0.0
    
    LOGGER.info("%s: (After Filtering)", type_label)
    LOGGER.info("  Kept Communities: %d / %d", n_filtered_communities, len(communities))

    
    LOGGER.info("%s:", type_label)
    LOGGER.info("  Precision: %.2f", precision)
    LOGGER.info("  Recall:    %.2f", recall)
    LOGGER.info("  F1 Score:  %.2f", f1)
    LOGGER.info("  Avg IoU:   %.2f", avg_iou)
    
    return {"precision": precision, "recall": recall, "f1": f1, "iou": avg_iou}


def main():
    output_dir = Path("output/simulation")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Generate Topology (Scaled up with Regions)
    LOGGER.info("=== Step 1: Generating Network Topology ===")
    topology = generate_topology(
        n_agents=200,
        n_servers=50,
        n_prefixes=10,
        n_regions=5,  # 5 Regions
        connectivity_ratio=0.2,
        seed=42,
    )
    
    # 2. Generate Baseline Features (Real Residuals)
    LOGGER.info("=== Step 2: Generating Baseline Measurements (Real Residuals) ===")
    baseline_df = generate_baseline_features(
        topology, 
        n_timesteps=300, 
        seed=42,
        use_real_residuals=True
    )
    
    # 3. Inject Events (Randomized & Hostile)
    LOGGER.info("=== Step 3: Injecting Ground Truth Events & Confounders ===")
    ground_truth_events = []
    
    np.random.seed(42)
    
    # Inject Regional Noise (Confounders) - 3 instances
    # These should NOT be detected as events on specific targets
    from cesnet.simulation import inject_regional_noise
    
    for i in range(3):
        region = np.random.choice(topology.regions)
        start = np.random.randint(20, 250)
        duration = np.random.randint(10, 30)
        severity = np.random.uniform(0.3, 0.6) # Moderate noise
        
        baseline_df = inject_regional_noise(
            baseline_df, topology, region, start_time=start, duration=duration, severity=severity
        )
    
    # Inject 10 Application Events (Lower Severity)
    for i in range(10):
        target = np.random.choice(topology.servers)
        start = np.random.randint(20, 250)
        duration = np.random.randint(10, 30)
        severity = np.random.uniform(0.05, 0.5) # Hostile: 5% to 50% degradation
        
        baseline_df, event = inject_application_event(
            baseline_df, topology, target, start_time=start, duration=duration, severity=severity
        )
        ground_truth_events.append(event)
        
    # Inject 5 Network Events (Lower Severity)
    for i in range(5):
        target = np.random.choice(topology.prefixes)
        start = np.random.randint(20, 250)
        duration = np.random.randint(15, 40)
        severity = np.random.uniform(0.1, 0.6) # Hostile: 10% to 60% degradation
        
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
    
    # Application graph (Dynamic Threshold + Median)
    LOGGER.info("--- Application Event Detection (Dynamic + Median) ---")
    from cesnet.bipartite import build_dynamic_graph
    
    app_graph = build_dynamic_graph(
        window_df,
        topology,
        target_type="server",
        feature="latency",
        aggregation="median",
        k_sigma=2.0,
    )
    
    app_communities = detect_communities(app_graph, resolution=0.5)
    LOGGER.info("Detected %d application communities", len(app_communities))
    
    # Network graph (Dynamic Threshold + Median)
    LOGGER.info("--- Network Event Detection (Dynamic + Median) ---")
    net_graph = build_dynamic_graph(
        window_df,
        topology,
        target_type="prefix",
        feature="jitter",
        aggregation="median",
        k_sigma=2.0,
    )
    
    net_communities = detect_communities(net_graph, resolution=1.0)
    LOGGER.info("Detected %d network communities", len(net_communities))
    
    # 5. Evaluate
    LOGGER.info("=== Step 5: Evaluating Detection Performance ===")
    
    # Evaluate Application Detection
    evaluate_detection(app_communities, active_window_events, "Application Event Detection", topology)
    
    # Evaluate Network Detection
    evaluate_detection(net_communities, active_window_events, "Network Event Detection", topology)
    
    # 6. Visualization (Full Graph)
    LOGGER.info("=== Step 6: Visualizing Communities ===")
    
    # Restore definitions for visualization
    app_events = [e for e in active_window_events if e.event_type == "application"]
    net_events = [e for e in active_window_events if e.event_type == "network"]
    
    # Skip individual community visualization for large scale run
    # visualize_communities(app_graph, app_communities, output_dir / "app_communities")
    # visualize_communities(net_graph, net_communities, output_dir / "net_communities")
    
    LOGGER.info("Generating full graph visualizations...")
    visualize_full_bipartite_graph(
        app_graph, 
        app_communities, 
        app_events, 
        output_dir / "application_full_graph.png",
        title="Application Layer (Median Aggregation)"
    )
    
    visualize_full_bipartite_graph(
        net_graph, 
        net_communities, 
        net_events, 
        output_dir / "network_full_graph.png",
        title="Network Layer (Median Aggregation)"
    )
    
    LOGGER.info("Pipeline complete! Outputs saved to %s", output_dir)


if __name__ == "__main__":
    main()
