"""
End-to-end experiment runner for CESNET-TimeSeries24.

This script orchestrates data loading, feature computation, graph-based incident
detection, supervised validation, baseline comparisons, evaluation, and report
artifact generation driven by a YAML configuration.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import yaml

import cesnet
from cesnet import baselines, eval as eval_mod, features as feat, graphs, io, preprocess as cpp, supervised, unsupervised, utils, viz
from cesnet.config import PipelineConfig


LOGGER = logging.getLogger("cesnet.experiments")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CESNET incident detection pipeline.")
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/default.yaml"), help="YAML configuration file.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    parser.add_argument("--labels", type=Path, default=None, help="Optional CSV with incident labels for evaluation.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override reports directory.")
    return parser.parse_args()


def load_config(path: Path) -> PipelineConfig:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    config = PipelineConfig()
    _update_dataclass(config, data or {})
    return config


def _update_dataclass(instance: Any, values: Dict[str, Any]) -> None:
    for field in dataclasses.fields(instance):
        if field.name not in values:
            continue
        current = getattr(instance, field.name)
        value = values[field.name]
        if dataclasses.is_dataclass(current):
            _update_dataclass(current, value)
        else:
            setattr(instance, field.name, value)


def derive_paths(config: PipelineConfig) -> dict[str, Path]:
    prefix = f"{config.dataset.entity_level}_{config.dataset.aggregation}"
    metrics_path = config.paths.processed_root / f"{prefix}_metrics.parquet"
    features_path = config.paths.processed_root / f"{prefix}_features.parquet"
    incidents_csv = config.paths.incidents_output
    return {"metrics": metrics_path, "features": features_path, "incidents": incidents_csv}


def ensure_features(config: PipelineConfig) -> tuple[pd.DataFrame, pd.Index]:
    """Load or compute feature matrix."""
    paths = derive_paths(config)
    metrics_path = paths["metrics"]
    features_path = paths["features"]

    if features_path.exists():
        LOGGER.info("Loading cached features from %s", features_path)
        feature_df = pd.read_parquet(features_path)
        entity_index = feature_df.attrs.get("entity_index")
        if entity_index is None:
            entity_index = pd.Index(sorted({col[0] for col in feature_df.columns if isinstance(col, tuple)}), name="entity")
        else:
            entity_index = pd.Index(entity_index, name="entity")
        return feature_df, entity_index

    LOGGER.info("Features not found; computing from raw data.")
    metrics_df, entity_index = io.load_metrics_matrix(
        raw_root=config.paths.raw_root,
        aggregation=config.dataset.aggregation,
        entity_level=config.dataset.entity_level,
        max_entities=config.dataset.max_entities,
        sample_stride=config.dataset.sample_stride,
        dropna_threshold=config.dataset.dropna_threshold,
        start_timestamp=config.dataset.start_timestamp,
        end_timestamp=config.dataset.end_timestamp,
    )

    time_index = io.load_time_index(config.paths.raw_root, config.dataset.aggregation)
    freq = io.aggregation_to_frequency(config.dataset.aggregation)
    metrics_df = cpp.align_to_time_index(metrics_df, time_index, freq)
    metrics_df = cpp.annotate_gaps(metrics_df)
    metrics_df = cpp.impute(metrics_df, strategy=config.dataset.imputation, seasonal_period=config.dataset.seasonal_period)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_parquet(metrics_path)

    feature_df = feat.build_feature_matrix(
        metrics_df,
        windows=config.features.windows,
        include_deltas=config.features.include_deltas,
        include_pct_change=config.features.include_pct_change,
        include_zscore=config.features.include_zscore,
        include_stl_residual=config.features.include_stl_residual,
        stl_period=config.features.stl_period,
        robust_scaler=config.features.robust_scaler,
        clip_zscore=config.features.clip_zscore,
        entity_index=entity_index,
    )
    feature_df.to_parquet(features_path)
    return feature_df, entity_index


def run_pipeline(config: PipelineConfig, labels_path: Optional[Path] = None) -> dict:
    """Execute the pipeline and return summary statistics."""
    utils.set_deterministic_seed(config.seed)
    feature_df, entity_index = ensure_features(config)

    graph_builder = graphs.GraphBuilder(
        similarity=config.graph.similarity,
        window=config.graph.window,
        top_k=config.graph.top_k,
        similarity_threshold=config.graph.similarity_threshold,
        multiplex=config.graph.multiplex,
        weight_aggregation=config.graph.weight_aggregation,
    )
    detector = unsupervised.CommunityIncidentDetector(
        graph_builder=graph_builder,
        community_algorithm=config.detector.community_algorithm,
        resolution=config.detector.resolution,
        min_community_size=config.detector.min_community_size,
        edge_density_weight=config.detector.edge_density_weight,
        zscore_weight=config.detector.zscore_weight,
        spectral_weight=config.detector.spectral_weight,
        incident_min_duration=config.detector.incident_min_duration,
        incident_merge_iou=config.detector.incident_merge_iou,
    )

    LOGGER.info("Running unsupervised community detector.")
    start_time = time.time()
    incidents = detector.detect(feature_df)
    latency = time.time() - start_time
    LOGGER.info("Detector produced %d incidents in %.2f seconds.", len(incidents), latency)

    paths = derive_paths(config)
    incidents_data = [incident.to_dict() for incident in incidents]
    paths["incidents"].parent.mkdir(parents=True, exist_ok=True)
    paths["incidents"].write_text(json.dumps(incidents_data, indent=2), encoding="utf-8")
    LOGGER.info("Saved incidents to %s", paths["incidents"])

    results: dict[str, Any] = {
        "incident_count": len(incidents),
        "latency_seconds": latency,
        "incidents_path": str(paths["incidents"]),
    }

    label_data = None
    labels = None
    if labels_path and labels_path.exists():
        LOGGER.info("Loading labels from %s", labels_path)
        label_data = pd.read_csv(labels_path)
        labels = label_data["label"].to_numpy()
    else:
        LOGGER.info("No labels provided; skipping supervised training.")

    if incidents and labels is not None and len(labels) == len(incidents):
        validator = supervised.IncidentValidator(
            model=config.validator.model,
            max_depth=config.validator.max_depth,
            learning_rate=config.validator.learning_rate,
            n_estimators=config.validator.n_estimators,
            subsample=config.validator.subsample,
            colsample_bytree=config.validator.colsample_bytree,
            class_weight=config.validator.class_weight,
            calibration=config.validator.calibration,
            shap_background_samples=config.validator.shap_background_samples,
            random_state=config.seed,
        )
        validator.fit(incidents, labels)
        validation_results = validator.predict_proba(incidents)
        scores = [result.probability for result in validation_results]
        summary = eval_mod.evaluate_incidents(
            incidents,
            labels=labels,
            scores=scores,
            truth_incidents=label_data if label_data is not None else None,
            population_size=len(entity_index),
            threshold=0.5,
        )
        results["metrics"] = summary.metrics
        pr_curve_path = config.paths.figures_root / "precision_recall.png"
        if summary.precision_recall is not None:
            viz.plot_precision_recall(summary.precision_recall, pr_curve_path)
            results["precision_recall_figure"] = str(pr_curve_path)
        if summary.detection_delays:
            latency_hist_path = config.paths.figures_root / "latency_histogram.png"
            viz.plot_latency_histogram(summary.detection_delays, config.evaluation.latency_benchmark["target_seconds"], latency_hist_path)
            results["latency_histogram"] = str(latency_hist_path)
        shap_summary = validator.explain(incidents)
        if shap_summary:
            shap_path = config.paths.figures_root / "validator_shap.png"
            viz.plot_shap_summary(shap_summary, shap_path)
            results["shap_summary"] = str(shap_path)
    else:
        results["metrics"] = {}

    # Run baseline detectors for comparison
    baseline_scores = baselines.run_unsupervised_baselines(feature_df, config.baselines.unsupervised)
    results["baseline_scores"] = {name: scores.tolist() for name, scores in baseline_scores.items()}

    manifest_path = config.paths.processed_root / "run_manifest.json"
    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    LOGGER.info("Run manifest written to %s", manifest_path)
    return results


def main() -> int:
    args = parse_args()
    cesnet.configure_logging(args.log_level)
    config = load_config(args.config)
    if args.output_dir:
        config.paths.figures_root = Path(args.output_dir) / "figures"
        config.paths.incidents_output = Path(args.output_dir) / "incidents.json"
    utils.ensure_directory(config.paths.figures_root)
    results = run_pipeline(config, labels_path=args.labels)
    LOGGER.info("Pipeline complete. Summary: %s", json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
