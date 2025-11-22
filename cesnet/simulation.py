"""
Simulation module for generating synthetic network monitoring topology and events.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)


@dataclass
class NetworkTopology:
    """Represents a simulated network monitoring topology."""
    
    agents: list[str]
    servers: list[str]
    prefixes: list[str]
    regions: list[str]
    agent_to_region: dict[str, str]
    server_to_prefix: dict[str, str]
    agent_server_pairs: list[tuple[str, str]]
    agent_prefix_pairs: list[tuple[str, str]]


@dataclass
class GroundTruthEvent:
    """Represents a ground truth event for evaluation."""
    
    event_id: str
    event_type: str  # "application" or "network"
    affected_agents: list[str]
    affected_target: str  # server ID or prefix ID
    start_time: int
    end_time: int
    severity: float  # 0.0 to 1.0


def generate_topology(
    n_agents: int = 50,
    n_servers: int = 20,
    n_prefixes: int = 5,
    n_regions: int = 5,
    connectivity_ratio: float = 0.3,
    seed: Optional[int] = None,
) -> NetworkTopology:
    """
    Generate a synthetic network monitoring topology.
    
    Args:
        n_agents: Number of monitoring agents.
        n_servers: Number of servers to monitor.
        n_prefixes: Number of network prefixes.
        n_regions: Number of geographic regions.
        connectivity_ratio: Ratio of agent-server connections (0.0 to 1.0).
        seed: Random seed for reproducibility.
    
    Returns:
        NetworkTopology object.
    """
    if seed is not None:
        np.random.seed(seed)
    
    agents = [f"agent_{i}" for i in range(n_agents)]
    servers = [f"server_{i}" for i in range(n_servers)]
    prefixes = [f"prefix_{i}" for i in range(n_prefixes)]
    regions = [f"region_{i}" for i in range(n_regions)]
    
    # Assign agents to regions
    agent_to_region = {
        agent: regions[i % n_regions]
        for i, agent in enumerate(agents)
    }
    
    # Assign servers to prefixes
    server_to_prefix = {
        server: prefixes[i % n_prefixes] 
        for i, server in enumerate(servers)
    }
    
    # Generate agent-server pairs
    agent_server_pairs = []
    for agent in agents:
        # Each agent monitors a subset of servers
        n_connections = max(1, int(n_servers * connectivity_ratio))
        selected_servers = np.random.choice(servers, size=n_connections, replace=False)
        for server in selected_servers:
            agent_server_pairs.append((agent, server))
    
    # Derive agent-prefix pairs from agent-server pairs
    agent_prefix_pairs = []
    for agent, server in agent_server_pairs:
        prefix = server_to_prefix[server]
        if (agent, prefix) not in agent_prefix_pairs:
            agent_prefix_pairs.append((agent, prefix))
    
    LOGGER.info(
        "Generated topology: %d agents, %d servers, %d prefixes, %d regions",
        len(agents), len(servers), len(prefixes), len(regions)
    )
    
    return NetworkTopology(
        agents=agents,
        servers=servers,
        prefixes=prefixes,
        regions=regions,
        agent_to_region=agent_to_region,
        server_to_prefix=server_to_prefix,
        agent_server_pairs=agent_server_pairs,
        agent_prefix_pairs=agent_prefix_pairs,
    )


def load_real_residuals(parquet_path: str = "data/cesnet/processed_sample/ip_10min_metrics.parquet") -> dict[str, np.ndarray]:
    """
    Load real data residuals from parquet file.
    Returns a dictionary mapping feature names to arrays of residuals.
    """
    try:
        df = pd.read_parquet(parquet_path)
        residuals = {}
        
        # Map simulation features to real metrics
        feature_map = {
            "latency": "avg_duration",
            "payload_size": "n_bytes",
            "ttl": "avg_ttl",
            "packet_loss": "n_packets", # Proxy: variance in packet count
            "jitter": "avg_duration",   # Proxy: variance in duration
        }
        
        for sim_feat, real_metric in feature_map.items():
            # Extract all columns for this metric (level 1 of MultiIndex)
            # The columns are (entity, metric)
            try:
                # Get data for this metric across all entities
                metric_data = df.xs(real_metric, axis=1, level=1)
                
                # Calculate residuals: value - mean
                # We flatten the entire dataframe to get a pool of residuals
                vals = metric_data.values.flatten()
                vals = vals[~np.isnan(vals)] # Remove NaNs
                
                if len(vals) > 0:
                    mean_val = np.mean(vals)
                    std_val = np.std(vals)
                    # Standardize to get z-scores, then we can scale them to our baseline
                    # Or just keep raw residuals if units match? 
                    # Latency: real is seconds (avg_duration), ours is ms.
                    # Let's store standardized residuals (z-scores) and scale them later
                    residuals[sim_feat] = (vals - mean_val) / (std_val + 1e-6)
                    LOGGER.info("Loaded %d residuals for %s (from %s)", len(vals), sim_feat, real_metric)
            except KeyError:
                LOGGER.warning("Metric %s not found in real data", real_metric)
                
        return residuals
    except Exception as e:
        LOGGER.warning("Failed to load real residuals: %s. Using Gaussian noise.", e)
        return {}


def generate_baseline_features(
    topology: NetworkTopology,
    n_timesteps: int = 100,
    seed: Optional[int] = None,
    use_real_residuals: bool = True,
) -> pd.DataFrame:
    """
    Generate baseline feature measurements (no anomalies).
    
    Args:
        topology: Network topology.
        n_timesteps: Number of time steps.
        seed: Random seed.
        use_real_residuals: Whether to sample residuals from real data.
    
    Returns:
        DataFrame with columns: timestamp, agent, target, target_type, feature, value.
    """
    if seed is not None:
        np.random.seed(seed)
        
    residuals_pool = {}
    if use_real_residuals:
        residuals_pool = load_real_residuals()
    
    records = []
    
    def get_noise(feature, n, scale=1.0):
        if feature in residuals_pool:
            # Sample from real standardized residuals and scale
            res = np.random.choice(residuals_pool[feature], size=n)
            return res * scale
        else:
            # Fallback to Gaussian
            return np.random.normal(0, scale, size=n)
    
    # Application features (agent-server)
    n_records = n_timesteps * len(topology.agent_server_pairs)
    
    # Vectorized generation would be faster, but keeping loop for clarity/structure match
    # Let's generate noise arrays upfront for speed
    lat_noise = get_noise("latency", n_records, scale=10)
    pay_noise = get_noise("payload_size", n_records, scale=200)
    
    idx = 0
    for t in range(n_timesteps):
        for agent, server in topology.agent_server_pairs:
            # Normal baseline values + Noise
            latency = 50 + lat_noise[idx]
            payload = 1024 + pay_noise[idx]
            response = 200 if np.random.rand() > 0.01 else 500
            
            records.append({
                "timestamp": t,
                "agent": agent,
                "target": server,
                "target_type": "server",
                "feature": "latency",
                "value": max(0, latency),
            })
            records.append({
                "timestamp": t,
                "agent": agent,
                "target": server,
                "target_type": "server",
                "feature": "payload_size",
                "value": max(0, payload),
            })
            records.append({
                "timestamp": t,
                "agent": agent,
                "target": server,
                "target_type": "server",
                "feature": "response_code",
                "value": response,
            })
            idx += 1
    
    # Network features (agent-prefix, aggregated)
    n_net_records = n_timesteps * len(topology.agent_prefix_pairs)
    ttl_noise = get_noise("ttl", n_net_records, scale=5)
    jit_noise = get_noise("jitter", n_net_records, scale=2)
    
    idx = 0
    for t in range(n_timesteps):
        for agent, prefix in topology.agent_prefix_pairs:
            # Normal baseline values
            ttl = 64 + ttl_noise[idx]
            loss = np.random.uniform(0, 0.01)
            jitter = 5 + jit_noise[idx]
            
            records.append({
                "timestamp": t,
                "agent": agent,
                "target": prefix,
                "target_type": "prefix",
                "feature": "ttl",
                "value": max(0, ttl),
            })
            records.append({
                "timestamp": t,
                "agent": agent,
                "target": prefix,
                "target_type": "prefix",
                "feature": "packet_loss",
                "value": min(1.0, max(0, loss)),
            })
            records.append({
                "timestamp": t,
                "agent": agent,
                "target": prefix,
                "target_type": "prefix",
                "feature": "jitter",
                "value": max(0, jitter),
            })
            idx += 1
    
    df = pd.DataFrame(records)
    LOGGER.info("Generated baseline features: %d records (Real Residuals: %s)", len(df), bool(residuals_pool))
    return df


def inject_application_event(
    baseline_df: pd.DataFrame,
    topology: NetworkTopology,
    target_server: str,
    start_time: int,
    duration: int,
    severity: float = 1.0,
) -> tuple[pd.DataFrame, GroundTruthEvent]:
    """
    Inject an application event (e.g., server failure) into the baseline data.
    
    Args:
        baseline_df: Baseline feature DataFrame.
        topology: Network topology.
        target_server: Server to inject the event on.
        start_time: Start timestamp of the event.
        duration: Duration of the event in time steps.
        severity: Severity multiplier (0.0 to 1.0).
    
    Returns:
        Modified DataFrame and GroundTruthEvent.
    """
    df = baseline_df.copy()
    end_time = start_time + duration
    
    # Find agents monitoring this server
    affected_agents = [agent for agent, server in topology.agent_server_pairs if server == target_server]
    
    # Inject anomalies
    mask = (
        (df["timestamp"] >= start_time) &
        (df["timestamp"] < end_time) &
        (df["target"] == target_server) &
        (df["agent"].isin(affected_agents))
    )
    
    # Increase latency
    latency_mask = mask & (df["feature"] == "latency")
    df.loc[latency_mask, "value"] *= (1 + 2 * severity)
    
    # Decrease payload (simulate errors)
    payload_mask = mask & (df["feature"] == "payload_size")
    df.loc[payload_mask, "value"] *= (1 - 0.8 * severity)
    
    # Inject error codes
    response_mask = mask & (df["feature"] == "response_code")
    df.loc[response_mask, "value"] = 500
    
    event = GroundTruthEvent(
        event_id=f"app_{target_server}_{start_time}",
        event_type="application",
        affected_agents=affected_agents,
        affected_target=target_server,
        start_time=start_time,
        end_time=end_time,
        severity=severity,
    )
    
    LOGGER.info(
        "Injected application event: %s (agents=%d, severity=%.2f)",
        event.event_id, len(affected_agents), severity
    )
    
    return df, event


def inject_network_event(
    baseline_df: pd.DataFrame,
    topology: NetworkTopology,
    target_prefix: str,
    start_time: int,
    duration: int,
    severity: float = 1.0,
) -> tuple[pd.DataFrame, GroundTruthEvent]:
    """
    Inject a network event (e.g., prefix outage) into the baseline data.
    
    Args:
        baseline_df: Baseline feature DataFrame.
        topology: Network topology.
        target_prefix: Prefix to inject the event on.
        start_time: Start timestamp of the event.
        duration: Duration of the event in time steps.
        severity: Severity multiplier (0.0 to 1.0).
    
    Returns:
        Modified DataFrame and GroundTruthEvent.
    """
    df = baseline_df.copy()
    end_time = start_time + duration
    
    # Find agents monitoring this prefix
    affected_agents = [agent for agent, prefix in topology.agent_prefix_pairs if prefix == target_prefix]
    
    # Inject anomalies
    mask = (
        (df["timestamp"] >= start_time) &
        (df["timestamp"] < end_time) &
        (df["target"] == target_prefix) &
        (df["agent"].isin(affected_agents))
    )
    
    # Decrease TTL (simulate routing issues)
    ttl_mask = mask & (df["feature"] == "ttl")
    df.loc[ttl_mask, "value"] *= (1 - 0.3 * severity)
    
    # Increase packet loss
    loss_mask = mask & (df["feature"] == "packet_loss")
    df.loc[loss_mask, "value"] = np.minimum(1.0, df.loc[loss_mask, "value"] + 0.2 * severity)
    
    # Increase jitter
    jitter_mask = mask & (df["feature"] == "jitter")
    df.loc[jitter_mask, "value"] *= (1 + 3 * severity)
    
    event = GroundTruthEvent(
        event_id=f"net_{target_prefix}_{start_time}",
        event_type="network",
        affected_agents=affected_agents,
        affected_target=target_prefix,
        start_time=start_time,
        end_time=end_time,
        severity=severity,
    )
    
    LOGGER.info(
        "Injected network event: %s (agents=%d, severity=%.2f)",
        event.event_id, len(affected_agents), severity
    )
    
    return df, event


def inject_regional_noise(
    baseline_df: pd.DataFrame,
    topology: NetworkTopology,
    target_region: str,
    start_time: int,
    duration: int,
    severity: float = 0.5,
) -> pd.DataFrame:
    """
    Inject correlated noise into a specific region (Confounder).
    This does NOT create a GroundTruthEvent.
    
    Args:
        baseline_df: Baseline feature DataFrame.
        topology: Network topology.
        target_region: Region to inject noise into.
        start_time: Start timestamp.
        duration: Duration.
        severity: Severity of noise (0.0 to 1.0).
    
    Returns:
        Modified DataFrame.
    """
    df = baseline_df.copy()
    end_time = start_time + duration
    
    # Find agents in this region
    affected_agents = [agent for agent, region in topology.agent_to_region.items() if region == target_region]
    
    if not affected_agents:
        LOGGER.warning("No agents found in region %s", target_region)
        return df
        
    LOGGER.info("Injecting regional noise in %s (%d agents) at t=%d-%d, severity=%.2f", 
                target_region, len(affected_agents), start_time, end_time, severity)
    
    # Inject anomalies (e.g., slight latency bump for ALL targets monitored by these agents)
    mask = (
        (df["timestamp"] >= start_time) &
        (df["timestamp"] < end_time) &
        (df["agent"].isin(affected_agents))
    )
    
    # Increase latency (Network congestion in region)
    # Noise is usually milder than a full outage
    latency_mask = mask & (df["feature"] == "latency")
    df.loc[latency_mask, "value"] *= (1 + 0.5 * severity)
    
    # Increase jitter
    jitter_mask = mask & (df["feature"] == "jitter")
    df.loc[jitter_mask, "value"] *= (1 + 1.0 * severity)
    
    return df
