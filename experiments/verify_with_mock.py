"""
Verification script using mock data for graph-based incident detection.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

# Add project root to path
sys.path.append(str(Path(__file__).parents[1]))

from cesnet.detection import build_similarity_graph, detect_communities, classify_event

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("verify_with_mock")

def generate_mock_data(n_agents=20, n_steps=100):
    """Generate mock data with two distinct communities."""
    # Agents 0-9: App Event (correlated avg_duration)
    # Agents 10-19: Network Event (correlated avg_ttl)
    
    timestamps = pd.date_range("2024-01-01", periods=n_steps, freq="10T")
    entities = [str(i) for i in range(n_agents)]
    
    # Base noise
    data = np.random.normal(0, 0.1, size=(n_steps, n_agents))
    
    # Inject signals
    # Group A: App Event (correlated avg_duration)
    signal_a = np.sin(np.linspace(0, 10, n_steps)) * 5
    data[:, :10] += signal_a[:, None]
    
    # Group B: Network Event (correlated avg_ttl)
    signal_b = np.cos(np.linspace(0, 10, n_steps)) * 5
    # We'll put this in a different metric later
    
    # Create MultiIndex DataFrame
    # metrics: avg_duration, avg_ttl, n_packets
    # transforms: raw, zscore_w12
    
    frames = []
    
    # 1. avg_duration (App Signal for Group A)
    df_dur = pd.DataFrame(data, index=timestamps, columns=entities)
    # Add Group B noise (uncorrelated in duration)
    df_dur.iloc[:, 10:] = np.random.normal(0, 1, size=(n_steps, 10))
    
    for transform in ["raw", "zscore_w12"]:
        temp = df_dur.copy()
        temp.columns = pd.MultiIndex.from_product([entities, ["avg_duration"], [transform]], names=["entity", "metric", "transform"])
        frames.append(temp)
        
    # 2. avg_ttl (Network Signal for Group B)
    data_ttl = np.random.normal(0, 0.1, size=(n_steps, n_agents))
    data_ttl[:, 10:] += signal_b[:, None] # Group B correlated here
    
    df_ttl = pd.DataFrame(data_ttl, index=timestamps, columns=entities)
    
    for transform in ["raw", "zscore_w12"]:
        temp = df_ttl.copy()
        temp.columns = pd.MultiIndex.from_product([entities, ["avg_ttl"], [transform]], names=["entity", "metric", "transform"])
        frames.append(temp)
        
    # 3. Other metrics (noise)
    for metric in ["n_packets", "tcp_udp_ratio_packets", "n_bytes", "dir_ratio_bytes"]:
        df_noise = pd.DataFrame(np.random.normal(0, 1, size=(n_steps, n_agents)), index=timestamps, columns=entities)
        for transform in ["raw", "zscore_w12"]:
            temp = df_noise.copy()
            temp.columns = pd.MultiIndex.from_product([entities, [metric], [transform]], names=["entity", "metric", "transform"])
            frames.append(temp)
            
    # Concat
    features_df = pd.concat(frames, axis=1).sort_index(axis=1)
    return features_df

def main():
    LOGGER.info("Generating mock data...")
    features_df = generate_mock_data()
    
    # 1. Detect App Event (using avg_duration)
    LOGGER.info("--- Test Case 1: App Event Detection (avg_duration) ---")
    graph = build_similarity_graph(
        features_df, 
        metric="avg_duration", 
        transform="zscore_w12", 
        correlation_threshold=0.8
    )
    
    communities = detect_communities(graph, resolution=1.0)
    LOGGER.info("Detected %d communities", len(communities))
    
    for i, comm in enumerate(communities):
        if len(comm) < 2: continue
        
        # Check if this is the App Group (0-9)
        is_app_group = any(int(node) < 10 for node in comm)
        
        classification = classify_event(
            comm, 
            features_df,
            network_features=["avg_ttl"],
            app_features=["avg_duration"],
            transform="zscore_w12"
        )
        
        LOGGER.info("Community %d: Nodes=%s, Type=%s, Conf=%.2f", i, list(comm)[:5], classification["type"], classification["confidence"])
        
        if is_app_group:
            if classification["type"] == "application_event":
                LOGGER.info("SUCCESS: Correctly identified Application Event for Group A")
            else:
                LOGGER.error("FAILURE: Failed to identify Application Event for Group A")

    # 2. Detect Network Event (using avg_ttl)
    LOGGER.info("\n--- Test Case 2: Network Event Detection (avg_ttl) ---")
    graph = build_similarity_graph(
        features_df, 
        metric="avg_ttl", 
        transform="zscore_w12", 
        correlation_threshold=0.8
    )
    
    communities = detect_communities(graph, resolution=1.0)
    LOGGER.info("Detected %d communities", len(communities))
    
    for i, comm in enumerate(communities):
        if len(comm) < 2: continue
        
        # Check if this is the Network Group (10-19)
        is_net_group = any(int(node) >= 10 for node in comm)
        
        classification = classify_event(
            comm, 
            features_df,
            network_features=["avg_ttl"],
            app_features=["avg_duration"],
            transform="zscore_w12"
        )
        
        LOGGER.info("Community %d: Nodes=%s, Type=%s, Conf=%.2f", i, list(comm)[:5], classification["type"], classification["confidence"])
        
        if is_net_group:
            if classification["type"] == "network_event":
                LOGGER.info("SUCCESS: Correctly identified Network Event for Group B")
            else:
                LOGGER.error("FAILURE: Failed to identify Network Event for Group B")

if __name__ == "__main__":
    main()
