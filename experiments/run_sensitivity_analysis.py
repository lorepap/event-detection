import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from cesnet.simulation import (
    generate_topology, 
    generate_baseline_features, 
    inject_application_event, 
    inject_network_event,
    inject_regional_noise
)
from cesnet.bipartite import build_dynamic_graph
from cesnet.detection import detect_communities
from experiments.run_simulation_pipeline import evaluate_detection

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
LOGGER = logging.getLogger("sensitivity_analysis")

def run_sensitivity_sweep():
    output_dir = Path("output/sensitivity")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    severities = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    app_f1_scores = []
    net_f1_scores = []
    
    # 1. Generate Topology & Baseline ONCE (to save time)
    LOGGER.info("Generating Topology and Baseline...")
    topology = generate_topology(
        n_agents=200, n_servers=50, n_prefixes=10, n_regions=5, connectivity_ratio=0.2, seed=42
    )
    baseline_df_clean = generate_baseline_features(
        topology, n_timesteps=300, seed=42, use_real_residuals=True
    )
    
    for severity in severities:
        LOGGER.info("=== Testing Severity: %.2f ===", severity)
        
        # Copy baseline
        df = baseline_df_clean.copy()
        
        # Inject Events with FIXED severity
        ground_truth_events = []
        np.random.seed(42) # Consistent events
        
        # Regional Noise (Confounders) - Fixed severity 0.5
        for i in range(3):
            region = np.random.choice(topology.regions)
            start = np.random.randint(20, 250)
            duration = np.random.randint(10, 30)
            df = inject_regional_noise(df, topology, region, start, duration, severity=0.5)
            
        # App Events
        for i in range(10):
            target = np.random.choice(topology.servers)
            start = np.random.randint(20, 250)
            duration = np.random.randint(10, 30)
            df, event = inject_application_event(df, topology, target, start, duration, severity=severity)
            ground_truth_events.append(event)
            
        # Net Events
        for i in range(5):
            target = np.random.choice(topology.prefixes)
            start = np.random.randint(20, 250)
            duration = np.random.randint(15, 40)
            df, event = inject_network_event(df, topology, target, start, duration, severity=severity)
            ground_truth_events.append(event)
            
        # Select Window (Max Active)
        # Simplified: Just pick a window where we know events are active
        # e.g. t=200 to 205
        window_start = 200
        window_end = 205
        
        window_df = df[(df["timestamp"] >= window_start) & (df["timestamp"] < window_end)]
        active_events = [
            e for e in ground_truth_events 
            if e.start_time < window_end and e.end_time > window_start
        ]
        
        # Detection
        # App
        app_graph = build_dynamic_graph(
            window_df, topology, "server", "latency", aggregation="median", k_sigma=2.0
        )
        app_communities = detect_communities(app_graph, resolution=0.5)
        app_metrics = evaluate_detection(app_communities, active_events, "App", topology)
        app_f1_scores.append(app_metrics["f1"])
        
        # Net
        net_graph = build_dynamic_graph(
            window_df, topology, "prefix", "jitter", aggregation="median", k_sigma=2.0
        )
        net_communities = detect_communities(net_graph, resolution=1.0)
        net_metrics = evaluate_detection(net_communities, active_events, "Net", topology)
        net_f1_scores.append(net_metrics["f1"])
        
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(severities, app_f1_scores, marker='o', label='Application Events')
    plt.plot(severities, net_f1_scores, marker='s', label='Network Events')
    plt.xlabel('Anomaly Severity')
    plt.ylabel('F1 Score')
    plt.title('Sensitivity Analysis: F1 Score vs. Severity')
    plt.grid(True)
    plt.legend()
    plt.ylim(0, 1.1)
    
    plot_path = output_dir / "sensitivity_plot.png"
    plt.savefig(plot_path)
    LOGGER.info("Saved sensitivity plot to %s", plot_path)
    
    # Save CSV
    results_df = pd.DataFrame({
        "severity": severities,
        "app_f1": app_f1_scores,
        "net_f1": net_f1_scores
    })
    results_df.to_csv(output_dir / "sensitivity_results.csv", index=False)
    LOGGER.info("Saved results to CSV")

if __name__ == "__main__":
    run_sensitivity_sweep()
