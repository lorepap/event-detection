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
    connectivity_ratio: float = 0.3,
    seed: Optional[int] = None,
) -> NetworkTopology:
    """
    Generate a synthetic network monitoring topology.
    
    Args:
        n_agents: Number of monitoring agents.
        n_servers: Number of servers to monitor.
        n_prefixes: Number of network prefixes.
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
        "Generated topology: %d agents, %d servers, %d prefixes, %d agent-server pairs",
        len(agents), len(servers), len(prefixes), len(agent_server_pairs)
    )
    
    return NetworkTopology(
        agents=agents,
        servers=servers,
        prefixes=prefixes,
        server_to_prefix=server_to_prefix,
        agent_server_pairs=agent_server_pairs,
        agent_prefix_pairs=agent_prefix_pairs,
    )


def generate_baseline_features(
    topology: NetworkTopology,
    n_timesteps: int = 100,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Generate baseline feature measurements (no anomalies).
    
    Args:
        topology: Network topology.
        n_timesteps: Number of time steps.
        seed: Random seed.
    
    Returns:
        DataFrame with columns: timestamp, agent, target, target_type, feature, value.
    """
    if seed is not None:
        np.random.seed(seed)
    
    records = []
    
    # Application features (agent-server)
    app_features = ["latency", "payload_size", "response_code"]
    for t in range(n_timesteps):
        for agent, server in topology.agent_server_pairs:
            # Normal baseline values
            latency = np.random.normal(50, 10)  # ms
            payload = np.random.normal(1024, 200)  # bytes
            response = 200 if np.random.rand() > 0.01 else 500  # mostly 200 OK
            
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
    
    # Network features (agent-prefix, aggregated)
    net_features = ["ttl", "packet_loss", "jitter"]
    for t in range(n_timesteps):
        for agent, prefix in topology.agent_prefix_pairs:
            # Normal baseline values
            ttl = np.random.normal(64, 5)
            loss = np.random.uniform(0, 0.01)  # 0-1% loss
            jitter = np.random.normal(5, 2)  # ms
            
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
    
    df = pd.DataFrame(records)
    LOGGER.info("Generated baseline features: %d records", len(df))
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
