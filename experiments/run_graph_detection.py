"""
Reproduction script for graph-based incident detection.
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import networkx as nx

# Add project root to path
sys.path.append(str(Path(__file__).parents[1]))

from cesnet.detection import build_similarity_graph, detect_communities, classify_event

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("run_graph_detection")

def main():
    # Load features
    features_path = Path("data/cesnet/processed/ip_10min_features.parquet")
    if not features_path.exists():
        LOGGER.error("Features file not found: %s", features_path)
        return

    LOGGER.info("Loading features from %s...", features_path)
    features_df = pd.read_parquet(features_path)
    
    # Use a small slice for testing if dataset is huge
    # features_df = features_df.iloc[:1000] 
    
    # 1. Build Graph
    # Using 'avg_duration' (latency proxy) for similarity
    # We need to find the right column name. 
    # Assuming 'zscore_w12_avg_duration' or similar exists, but build_similarity_graph 
    # expects the metric name in the 'metric' level of MultiIndex.
    # The features_df should have MultiIndex columns (entity, metric).
    
    LOGGER.info("Building similarity graph...")
    # We use a raw metric or a z-score for correlation. 
    # The function now expects metric and transform explicitly.
    
    # Debug: Check feature variance
    metric = "avg_duration"
    transform = "raw"
    try:
        subset = features_df.xs(metric, level=1, axis=1)
        metric_df = subset.xs(transform, level=1, axis=1)
        LOGGER.info("Feature stats (raw):\n%s", metric_df.describe().iloc[:, :5])
        LOGGER.info("Feature variance (raw): %s", metric_df.var().mean())
    except Exception as e:
        LOGGER.error("Failed to inspect features: %s", e)

    graph = build_similarity_graph(
        features_df, 
        metric="avg_duration", 
        transform="raw", 
        correlation_threshold=0.1
    )
    
    # 2. Detect Communities
    LOGGER.info("Detecting communities...")
    communities = detect_communities(graph, resolution=1.0)
    
    # 3. Classify Events
    LOGGER.info("Classifying events...")
    results = []
    for i, comm in enumerate(communities):
        if len(comm) < 2:
            continue # Skip singletons
            
        classification = classify_event(
            comm, 
            features_df,
            network_features=["avg_ttl", "n_packets", "tcp_udp_ratio_packets"],
            app_features=["avg_duration", "n_bytes", "dir_ratio_bytes"]
        )
        classification["community_id"] = i
        classification["nodes"] = list(comm)[:5] # Sample
        results.append(classification)
        
    # Print Results
    LOGGER.info("Found %d significant communities.", len(results))
    for res in results:
        LOGGER.info(
            "Community %d (Size %d): Type=%s (Conf=%.2f) | Net=%.2f, App=%.2f",
            res["community_id"],
            res["size"],
            res["type"],
            res["confidence"],
            res["net_avg"],
            res["app_avg"]
        )

if __name__ == "__main__":
    main()
