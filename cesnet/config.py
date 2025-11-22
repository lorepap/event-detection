"""Configuration dataclasses used across the CESNET pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence


@dataclass(slots=True)
class PathsConfig:
    raw_root: Path = Path("data/cesnet/raw/ctts24")
    processed_root: Path = Path("data/cesnet/processed")
    interim_root: Path = Path("data/cesnet/interim")
    models_root: Path = Path("data/cesnet/models")
    figures_root: Path = Path("reports/figures")
    incidents_output: Path = Path("reports/tables/incidents.csv")


@dataclass(slots=True)
class DatasetConfig:
    aggregation: str = "10min"
    entity_level: str = "ip"
    max_entities: int = 5000
    sample_stride: int = 1
    dropna_threshold: float = 0.8
    start_timestamp: Optional[str] = None
    end_timestamp: Optional[str] = None
    imputation: str = "forward_fill"
    seasonal_period: int = 144


@dataclass(slots=True)
class FeatureConfig:
    windows: Sequence[int] = (6, 12, 72)
    include_deltas: bool = True
    include_pct_change: bool = True
    include_zscore: bool = True
    include_stl_residual: bool = True
    stl_period: int = 144
    robust_scaler: bool = True
    clip_zscore: Optional[float] = 6.0


@dataclass(slots=True)
class GraphConfig:
    similarity: str = "cosine"
    window: int = 12
    top_k: int = 10
    similarity_threshold: float = 0.6
    multiplex: bool = True
    weight_aggregation: str = "mean"


@dataclass(slots=True)
class DetectorConfig:
    community_algorithm: str = "leiden"
    resolution: float = 1.0
    min_community_size: int = 3
    edge_density_weight: float = 0.5
    zscore_weight: float = 0.5
    spectral_weight: float = 0.2
    incident_min_duration: int = 2
    incident_merge_iou: float = 0.4


@dataclass(slots=True)
class ValidatorConfig:
    model: str = "xgboost"
    max_depth: int = 6
    learning_rate: float = 0.1
    n_estimators: int = 300
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    class_weight: str | None = "balanced"
    calibration: bool = True
    shap_background_samples: int = 256


@dataclass(slots=True)
class BaselineConfig:
    unsupervised: Sequence[str] = ("isolation_forest", "one_class_svm", "lof", "copod")
    supervised: Sequence[str] = ("random_forest",)
    forecasting: Sequence[str] = ("sarima",)


@dataclass(slots=True)
class EvaluationConfig:
    metrics: Sequence[str] = ("f1", "precision", "recall", "detection_delay", "coverage")
    pr_curve: bool = True
    latency_benchmark: dict = field(default_factory=lambda: {"enabled": True, "batch_size": 5000, "horizon_minutes": 60, "target_seconds": 10})


@dataclass(slots=True)
class VisualizationConfig:
    timeline: bool = True
    community_heatmap: bool = True
    shap_summary: bool = True
    latency_histogram: bool = True


@dataclass(slots=True)
class PipelineConfig:
    seed: int = 1337
    paths: PathsConfig = field(default_factory=PathsConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    validator: ValidatorConfig = field(default_factory=ValidatorConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
