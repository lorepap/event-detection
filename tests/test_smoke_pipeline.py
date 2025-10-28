from pathlib import Path

import pandas as pd

from cesnet.config import PipelineConfig
from cesnet.features import build_feature_matrix
from cesnet.utils import ensure_directory
from experiments.run import derive_paths, run_pipeline

from .test_features import make_metrics_df


def test_smoke_pipeline(tmp_path: Path):
    config = PipelineConfig()
    config.paths.raw_root = tmp_path / "raw"
    config.paths.processed_root = tmp_path / "processed"
    config.paths.figures_root = tmp_path / "reports" / "figures"
    config.paths.incidents_output = tmp_path / "reports" / "incidents.json"
    ensure_directory(config.paths.raw_root)
    ensure_directory(config.paths.processed_root)
    ensure_directory(config.paths.figures_root)

    metrics_df = make_metrics_df(entities=("x", "y"), periods=24)
    feature_df = build_feature_matrix(metrics_df)
    paths = derive_paths(config)
    feature_df.to_parquet(paths["features"])

    results = run_pipeline(config)
    assert "incident_count" in results
    assert Path(results["incidents_path"]).exists()
