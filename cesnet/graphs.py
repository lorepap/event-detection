"""Graph construction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd
from pandas import IndexSlice


@dataclass(slots=True)
class GraphSnapshot:
    timestamp: pd.Timestamp
    graph: nx.Graph
    features: pd.DataFrame
    layers: Optional[dict[str, nx.Graph]] = None


class GraphBuilder:
    """Construct temporal similarity graphs over entity feature vectors."""

    def __init__(
        self,
        similarity: str = "cosine",
        window: int = 12,
        top_k: int = 10,
        similarity_threshold: float = 0.6,
        multiplex: bool = True,
        weight_aggregation: str = "mean",
    ) -> None:
        self.similarity = similarity
        self.window = window
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.multiplex = multiplex
        self.weight_aggregation = weight_aggregation

    def build_dynamic_graph(self, feature_df: pd.DataFrame) -> list[GraphSnapshot]:
        """Construct a list of graph snapshots across the feature timeline."""
        snapshots: list[GraphSnapshot] = []
        for idx, timestamp in enumerate(feature_df.index):
            start = max(0, idx + 1 - self.window)
            window_df = feature_df.iloc[start : idx + 1]
            snapshot = self._build_snapshot(window_df, timestamp)
            snapshots.append(snapshot)
        return snapshots

    def _build_snapshot(self, window_df: pd.DataFrame, timestamp: pd.Timestamp) -> GraphSnapshot:
        """Build a single snapshot graph from the provided window of features."""
        entity_vectors = self._aggregate_window(window_df)
        similarity_matrix = self._compute_similarity_matrix(entity_vectors)
        graph = self._similarity_to_graph(similarity_matrix, entity_vectors.index)
        layers = None
        if self.multiplex:
            layers = self._build_layers(window_df)
        for entity, vector in entity_vectors.iterrows():
            graph.nodes[entity]["vector"] = vector.to_numpy()
        return GraphSnapshot(timestamp=timestamp, graph=graph, features=entity_vectors, layers=layers)

    def _aggregate_window(self, window_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate entity features within the current window."""
        # We assume MultiIndex columns: (entity, metric, feature)
        entities = window_df.columns.get_level_values("entity").unique()
        vectors = []
        for entity in entities:
            sub = window_df.xs(entity, axis=1, level="entity")
            aggregated = sub.mean(axis=0, numeric_only=True)
            vectors.append(aggregated)
        entity_vectors = pd.DataFrame(vectors, index=entities)
        entity_vectors = entity_vectors.fillna(0.0)
        return entity_vectors

    def _metric_family(self, metric_name: str) -> str:
        """Infer a coarse metric family name from metric label."""
        if "_" in metric_name:
            return metric_name.split("_", 1)[0]
        return metric_name

    def _build_layers(self, window_df: pd.DataFrame) -> dict[str, nx.Graph]:
        """Build per-metric-family layers for multiplex analysis."""
        metric_level = window_df.columns.names.index("metric")
        entities = window_df.columns.get_level_values("entity").unique()
        metrics = window_df.columns.get_level_values("metric").unique()
        families = sorted({self._metric_family(metric) for metric in metrics})
        layers: dict[str, nx.Graph] = {}
        for family in families:
            family_metrics = [m for m in metrics if self._metric_family(m) == family]
            if not family_metrics:
                continue
            family_df = window_df.loc[:, IndexSlice[:, family_metrics, :]]
            vectors = self._aggregate_window(family_df)
            sim = self._compute_similarity_matrix(vectors)
            layers[family] = self._similarity_to_graph(sim, vectors.index)
        return layers

    def _compute_similarity_matrix(self, vectors: pd.DataFrame) -> np.ndarray:
        """Compute pairwise similarity matrix."""
        data = vectors.to_numpy()
        if self.similarity == "cosine":
            norms = np.linalg.norm(data, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            normalized = data / norms
            sim = normalized @ normalized.T
        elif self.similarity == "pearson":
            sim = np.corrcoef(data)
        elif self.similarity == "spearman":
            from scipy.stats import spearmanr  # type: ignore

            sim, _ = spearmanr(data, axis=1)
        elif self.similarity == "granger":
            sim = self._granger_similarity(vectors)
        else:
            raise ValueError(f"Unsupported similarity metric: {self.similarity}")
        sim = np.nan_to_num(sim, nan=0.0, posinf=1.0, neginf=-1.0)
        np.fill_diagonal(sim, 1.0)
        return sim

    def _granger_similarity(self, vectors: pd.DataFrame) -> np.ndarray:
        """Approximate Granger causality similarity via pairwise F-statistics."""
        # Placeholder: approximate Granger causality via Pearson correlation scaled to [0,1].
        corr = np.corrcoef(vectors.to_numpy())
        corr = np.nan_to_num(corr, nan=0.0)
        corr = (corr + 1) / 2
        return corr

    def _similarity_to_graph(self, sim: np.ndarray, entities: Sequence[str]) -> nx.Graph:
        """Convert similarity matrix to a sparse graph."""
        graph = nx.Graph()
        for entity in entities:
            graph.add_node(entity)
        for i, src in enumerate(entities):
            similarities = sim[i]
            ranked_indices = np.argsort(similarities)[::-1]
            edges_added = 0
            for j in ranked_indices:
                if src == entities[j]:
                    continue
                weight = similarities[j]
                if weight < self.similarity_threshold:
                    break
                graph.add_edge(src, entities[j], weight=float(weight))
                edges_added += 1
                if edges_added >= self.top_k:
                    break
        return graph
