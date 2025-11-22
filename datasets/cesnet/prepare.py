"""
Data preparation pipeline for CESNET-TimeSeries24.

This script loads raw CSV shards, aligns them to canonical timestamp grids,
applies configurable preprocessing (gap handling, imputation), engineers
feature sets, and materializes processed parquet artifacts for downstream
modeling.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from cesnet import features as feat
from cesnet import io as cio
from cesnet import preprocess as cpp


LOGGER = logging.getLogger("cesnet.prepare")


@dataclasses.dataclass
class PrepareConfig:
    """Configuration options controlling dataset materialization."""

    raw_root: Path = Path("data/cesnet/raw/ctts24")
    processed_root: Path = Path("data/cesnet/processed")
    interim_root: Path = Path("data/cesnet/interim")
    aggregation: str = "10min"  # 10min, hourly, daily
    entity_level: str = "ip"  # ip, subnet, institution
    max_entities: Optional[int] = 5000
    sample_stride: int = 1
    dropna_threshold: float = 0.8
    start_timestamp: Optional[str] = None
    end_timestamp: Optional[str] = None
    imputation: str = "forward_fill"  # forward_fill, seasonal_mean, kalman, none
    seasonal_period: int = 144
    windows: tuple[int, ...] = (6, 12, 72)
    include_deltas: bool = True
    include_pct_change: bool = True
    include_zscore: bool = True
    include_stl_residual: bool = True
    stl_period: int = 144
    robust_scaler: bool = True
    clip_zscore: Optional[float] = 6.0
    write_features: bool = True
    metadata_name: str = "preparation_manifest.json"


def configure_logging(level: str = "INFO") -> None:
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def build_output_paths(config: PrepareConfig) -> tuple[Path, Path]:
    """Return (metrics_path, features_path) inside processed_root."""
    prefix = f"{config.entity_level}_{config.aggregation}"
    metrics_path = config.processed_root / f"{prefix}_metrics.parquet"
    features_path = config.processed_root / f"{prefix}_features.parquet"
    return metrics_path, features_path


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments into a namespace."""
    parser = argparse.ArgumentParser(description="Prepare CESNET-TimeSeries24 dataset.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/cesnet/raw/ctts24"), help="Root directory with downloaded raw files.")
    parser.add_argument("--processed-root", type=Path, default=Path("data/cesnet/processed"), help="Directory to store processed parquet outputs.")
    parser.add_argument("--interim-root", type=Path, default=Path("data/cesnet/interim"), help="Directory for intermediate artifacts.")
    parser.add_argument("--aggregation", type=str, default="10min", choices=["10min", "hourly", "daily"], help="Temporal aggregation level.")
    parser.add_argument("--entity-level", type=str, default="ip", choices=["ip", "subnet", "institution"], help="Entity granularity to materialize.")
    parser.add_argument("--max-entities", type=int, default=5000, help="Maximum number of entities to load.")
    parser.add_argument("--sample-stride", type=int, default=1, help="Keep every n-th entity after filtering by coverage.")
    parser.add_argument("--dropna-threshold", type=float, default=0.8, help="Minimum fraction of non-missing values per entity.")
    parser.add_argument("--start-timestamp", type=str, default=None, help="ISO 8601 inclusive start timestamp.")
    parser.add_argument("--end-timestamp", type=str, default=None, help="ISO 8601 exclusive end timestamp.")
    parser.add_argument("--imputation", type=str, default="forward_fill", choices=["forward_fill", "seasonal_mean", "kalman", "none"], help="Gap handling strategy.")
    parser.add_argument("--seasonal-period", type=int, default=144, help="Seasonal period (steps) for daily patterns at 10-minute frequency.")
    parser.add_argument("--windows", type=int, nargs="+", default=[6, 12, 72], help="Rolling window sizes (steps) for feature engineering.")
    parser.add_argument("--no-deltas", action="store_true", help="Disable delta features.")
    parser.add_argument("--no-pct-change", action="store_true", help="Disable percent-change features.")
    parser.add_argument("--no-zscore", action="store_true", help="Disable rolling z-score features.")
    parser.add_argument("--no-stl", action="store_true", help="Disable STL residual features.")
    parser.add_argument("--stl-period", type=int, default=144, help="Seasonal period passed to STL decomposition.")
    parser.add_argument("--no-robust-scaler", action="store_true", help="Disable per-entity robust scaling.")
    parser.add_argument("--clip-zscore", type=float, default=6.0, help="Clip limit applied to z-score features; negative disables clipping.")
    parser.add_argument("--no-write-features", action="store_true", help="Skip writing engineered feature parquet.")
    parser.add_argument("--metadata-name", type=str, default="preparation_manifest.json", help="Filename for metadata manifest.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    """Entrypoint for the prepare script."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    config = PrepareConfig(
        raw_root=args.raw_root,
        processed_root=args.processed_root,
        interim_root=args.interim_root,
        aggregation=args.aggregation,
        entity_level=args.entity_level,
        max_entities=args.max_entities,
        sample_stride=args.sample_stride,
        dropna_threshold=args.dropna_threshold,
        start_timestamp=args.start_timestamp,
        end_timestamp=args.end_timestamp,
        imputation=args.imputation,
        seasonal_period=args.seasonal_period,
        windows=tuple(args.windows),
        include_deltas=not args.no_deltas,
        include_pct_change=not args.no_pct_change,
        include_zscore=not args.no_zscore,
        include_stl_residual=not args.no_stl,
        stl_period=args.stl_period,
        robust_scaler=not args.no_robust_scaler,
        clip_zscore=None if args.clip_zscore < 0 else args.clip_zscore,
        write_features=not args.no_write_features,
        metadata_name=args.metadata_name,
    )

    LOGGER.info("Loading dataset (level=%s, aggregation=%s)", config.entity_level, config.aggregation)
    metadata = cio.discover_raw_layout(config.raw_root)
    if not metadata.files:
        LOGGER.warning("No raw files discovered under %s. Did you run the downloader?", config.raw_root)

    metrics_df, entity_index = cio.load_metrics_matrix(
        raw_root=config.raw_root,
        aggregation=config.aggregation,
        entity_level=config.entity_level,
        max_entities=config.max_entities,
        sample_stride=config.sample_stride,
        dropna_threshold=config.dropna_threshold,
        start_timestamp=config.start_timestamp,
        end_timestamp=config.end_timestamp,
    )

    LOGGER.info("Loaded metrics matrix with shape %s", metrics_df.shape)
    time_index = cio.load_time_index(config.raw_root, config.aggregation)
    metrics_df = cpp.align_to_time_index(metrics_df, time_index, freq=cio.aggregation_to_frequency(config.aggregation))
    LOGGER.info("Aligned metrics to canonical grid (%d timestamps).", len(metrics_df))

    metrics_df = cpp.annotate_gaps(metrics_df)
    metrics_df = cpp.impute(metrics_df, strategy=config.imputation, seasonal_period=config.seasonal_period)
    LOGGER.info("Completed preprocessing using strategy=%s", config.imputation)

    if config.start_timestamp or config.end_timestamp:
        metrics_df = metrics_df.loc[config.start_timestamp:config.end_timestamp]
        LOGGER.info(
            "Trimmed metrics to requested window (%s → %s); %d rows remain.",
            config.start_timestamp,
            config.end_timestamp,
            len(metrics_df),
        )

    metrics_path, features_path = build_output_paths(config)
    if metrics_df.attrs:
        # Drop large pandas attrs (e.g., gap masks) that break parquet metadata serialization.
        metrics_df.attrs.clear()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Writing metrics parquet to %s", metrics_path)
    metrics_df.to_parquet(metrics_path, engine="pyarrow")

    features_df: Optional[pd.DataFrame] = None
    if config.write_features:
        LOGGER.info("Engineering feature matrix.")
        features_df = feat.build_feature_matrix(
            metrics_df,
            windows=config.windows,
            include_deltas=config.include_deltas,
            include_pct_change=config.include_pct_change,
            include_zscore=config.include_zscore,
            include_stl_residual=config.include_stl_residual,
            stl_period=config.stl_period,
            robust_scaler=config.robust_scaler,
            clip_zscore=config.clip_zscore,
            entity_index=entity_index,
        )
        LOGGER.info("Writing features parquet to %s", features_path)
        if features_df.attrs:
            # Clear attrs that stash pandas objects incompatible with parquet metadata.
            features_df.attrs.clear()
        features_df.to_parquet(features_path, engine="pyarrow")

    manifest = {
        "entity_level": config.entity_level,
        "aggregation": config.aggregation,
        "max_entities": config.max_entities,
        "sample_stride": config.sample_stride,
        "dropna_threshold": config.dropna_threshold,
        "start_timestamp": config.start_timestamp,
        "end_timestamp": config.end_timestamp,
        "imputation": config.imputation,
        "windows": config.windows,
        "include_deltas": config.include_deltas,
        "include_pct_change": config.include_pct_change,
        "include_zscore": config.include_zscore,
        "include_stl_residual": config.include_stl_residual,
        "stl_period": config.stl_period,
        "robust_scaler": config.robust_scaler,
        "clip_zscore": config.clip_zscore,
        "metrics_path": str(metrics_path),
        "features_path": str(features_path) if features_df is not None else None,
        "rows": len(metrics_df),
        "columns": metrics_df.shape[1],
        "feature_columns": None if features_df is None else features_df.shape[1],
        "entity_index": entity_index.to_dict() if hasattr(entity_index, "to_dict") else list(entity_index),
    }

    manifest_path = config.processed_root / config.metadata_name
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Wrote preparation manifest to %s", manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
