"""Community-based incident detection."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import FrozenSet, Iterable, List, Optional, Sequence, Set

import networkx as nx
import numpy as np
import pandas as pd

from .graphs import GraphBuilder, GraphSnapshot


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class CommunityScore:
    timestamp: pd.Timestamp
    members: FrozenSet[str]
    score: float
    zscore_component: float
    density_component: float
    spectral_component: float
    dominant_metrics: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Incident:
    incident_id: str
    start: pd.Timestamp
    end: pd.Timestamp
    members: Set[str]
    scores: list[CommunityScore] = field(default_factory=list)

    def update(self, community_score: CommunityScore) -> None:
        self.scores.append(community_score)
        self.end = community_score.timestamp
        self.members.update(community_score.members)

    def jaccard(self, members: Set[str]) -> float:
        intersection = len(self.members & members)
        union = len(self.members | members)
        return intersection / union if union else 0.0

    @property
    def duration(self) -> int:
        return len(self.scores)

    def to_dict(self) -> dict:
        return {
            "incident_id": self.incident_id,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "duration_steps": self.duration,
            "members": sorted(self.members),
            "scores": [
                {
                    "timestamp": score.timestamp.isoformat(),
                    "score": score.score,
                    "zscore_component": score.zscore_component,
                    "density_component": score.density_component,
                    "spectral_component": score.spectral_component,
                    "dominant_metrics": score.dominant_metrics,
                }
                for score in self.scores
            ],
        }


class CommunityIncidentDetector:
    """Graph-based unsupervised incident detector."""

    def __init__(
        self,
        graph_builder: GraphBuilder,
        community_algorithm: str = "leiden",
        resolution: float = 1.0,
        min_community_size: int = 3,
        edge_density_weight: float = 0.5,
        zscore_weight: float = 0.5,
        spectral_weight: float = 0.2,
        incident_min_duration: int = 2,
        incident_merge_iou: float = 0.4,
    ) -> None:
        self.graph_builder = graph_builder
        self.community_algorithm = community_algorithm
        self.resolution = resolution
        self.min_community_size = min_community_size
        self.edge_density_weight = edge_density_weight
        self.zscore_weight = zscore_weight
        self.spectral_weight = spectral_weight
        self.incident_min_duration = incident_min_duration
        self.incident_merge_iou = incident_merge_iou
        self._incident_counter = itertools.count(1)

    def detect(self, feature_df: pd.DataFrame) -> list[Incident]:
        """Run the full detection pipeline."""
        snapshots = self.graph_builder.build_dynamic_graph(feature_df)
        incidents: list[Incident] = []
        active: list[Incident] = []
        for snapshot in snapshots:
            community_scores = self._score_snapshot(snapshot)
            updated_incidents: list[Incident] = []
            for community_score in community_scores:
                incident = self._match_incident(active, set(community_score.members))
                if incident is None:
                    incident = Incident(
                        incident_id=f"incident_{next(self._incident_counter):04d}",
                        start=community_score.timestamp,
                        end=community_score.timestamp,
                        members=set(community_score.members),
                    )
                    active.append(incident)
                incident.update(community_score)
                updated_incidents.append(incident)
            # retire incidents not updated this snapshot
            stale = [inc for inc in active if inc not in updated_incidents]
            for incident in stale:
                if incident.duration >= self.incident_min_duration:
                    incidents.append(incident)
                active.remove(incident)

        # finalize remaining incidents
        for incident in active:
            if incident.duration >= self.incident_min_duration:
                incidents.append(incident)
        return incidents

    def _match_incident(self, active: list[Incident], members: Set[str]) -> Optional[Incident]:
        """Find the best matching active incident based on membership overlap."""
        if not active:
            return None
        best_score = 0.0
        best_incident: Optional[Incident] = None
        for incident in active:
            score = incident.jaccard(members)
            if score > best_score:
                best_score = score
                best_incident = incident
        if best_score >= self.incident_merge_iou:
            return best_incident
        return None

    def _score_snapshot(self, snapshot: GraphSnapshot) -> list[CommunityScore]:
        """Score all communities identified in a snapshot."""
        communities = self._detect_communities(snapshot)
        scores: list[CommunityScore] = []
        graph_density = nx.density(snapshot.graph) if snapshot.graph.number_of_nodes() > 1 else 0.0
        for members in communities:
            if len(members) < self.min_community_size:
                continue
            density_component = self._edge_density(snapshot.graph, members) - graph_density
            zscore_component = self._community_zscore(snapshot.features, members)
            spectral_component = self._spectral_energy(snapshot.graph, members)
            combined = (
                self.edge_density_weight * density_component
                + self.zscore_weight * zscore_component
                + self.spectral_weight * spectral_component
            )
            dominant_metrics = self._dominant_metrics(snapshot.features, members)
            community_score = CommunityScore(
                timestamp=snapshot.timestamp,
                members=frozenset(members),
                score=float(combined),
                zscore_component=float(zscore_component),
                density_component=float(density_component),
                spectral_component=float(spectral_component),
                dominant_metrics=dominant_metrics,
            )
            scores.append(community_score)
        scores.sort(key=lambda item: item.score, reverse=True)
        return scores

    def _detect_communities(self, snapshot: GraphSnapshot) -> list[Set[str]]:
        """Run community detection algorithm on the snapshot graph."""
        if self.community_algorithm == "leiden":
            try:
                import igraph as ig  # type: ignore
                import leidenalg  # type: ignore

                ig_graph = ig.Graph.from_networkx(snapshot.graph)
                partition = leidenalg.find_partition(ig_graph, leidenalg.RBConfigurationVertexPartition, resolution_parameter=self.resolution)
                return [set(ig_graph.vs[community]["name"]) for community in partition]
            except Exception:  # pylint: disable=broad-except
                LOGGER.warning("Leiden algorithm unavailable; falling back to Louvain via networkx.")
        try:
            from networkx.algorithms.community import louvain_communities

            return [set(comm) for comm in louvain_communities(snapshot.graph, resolution=self.resolution, weight="weight")]
        except Exception:  # pylint: disable=broad-except
            from networkx.algorithms.community import greedy_modularity_communities

            return [set(comm) for comm in greedy_modularity_communities(snapshot.graph, weight="weight")]

    def _community_zscore(self, features: pd.DataFrame, members: Set[str]) -> float:
        """Compute mean z-score across community members if available."""
        try:
            z_columns = [col for col in features.columns if isinstance(col, tuple) and str(col[-1]).startswith("zscore")]
            if not z_columns:
                return float(features.loc[members].mean().mean())
            return float(features.loc[members, z_columns].mean().mean())
        except KeyError:
            return 0.0

    def _edge_density(self, graph: nx.Graph, members: Set[str]) -> float:
        """Compute edge density for a community."""
        subgraph = graph.subgraph(members)
        return nx.density(subgraph) if subgraph.number_of_nodes() > 1 else 0.0

    def _spectral_energy(self, graph: nx.Graph, members: Set[str]) -> float:
        """Compute normalized spectral energy via largest eigenvalue."""
        subgraph = graph.subgraph(members)
        if subgraph.number_of_edges() == 0:
            return 0.0
        adjacency = nx.to_numpy_array(subgraph, weight="weight")
        eigenvalues = np.linalg.eigvalsh(adjacency)
        largest = float(np.max(eigenvalues))
        return largest / len(members)

    def _dominant_metrics(self, features: pd.DataFrame, members: Set[str], top_k: int = 5) -> list[str]:
        """Return top metrics contributing to anomaly score based on magnitude."""
        sub = features.loc[members]
        if sub.empty:
            return []
        if "metric" not in sub.columns.names:
            # columns may not be multi-index: fallback to column names
            magnitudes = sub.abs().mean(axis=0).sort_values(ascending=False)
            return [str(col) for col in magnitudes.head(top_k).index]
        # collapse feature dimension
        aggregated = sub.abs().groupby(level="metric", axis=1).mean()
        ranked = aggregated.mean(axis=0).sort_values(ascending=False)
        return [str(idx) for idx in ranked.head(top_k).index]
