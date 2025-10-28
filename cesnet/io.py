"""Dataset IO routines for CESNET-TimeSeries24."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from .utils import ensure_datetime_index


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class RawLayout:
    root: Path
    files: list[Path]
    metadata: dict


def discover_raw_layout(raw_root: Path) -> RawLayout:
    """Inspect the raw dataset directory and summarize available files."""
    raw_root = Path(raw_root)
    files = sorted(p for p in raw_root.rglob("*") if p.is_file())
    metadata_path = raw_root / "download_manifest.json"
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    LOGGER.debug("Discovered %d raw files under %s", len(files), raw_root)
    return RawLayout(root=raw_root, files=files, metadata=metadata)


def aggregation_to_frequency(aggregation: str) -> str:
    """Map dataset aggregation specifier to pandas frequency alias."""
    mapping = {"10min": "10T", "hourly": "H", "daily": "D"}
    try:
        return mapping[aggregation]
    except KeyError as exc:
        raise ValueError(f"Unsupported aggregation: {aggregation}") from exc


def metrics_directory(raw_root: Path, aggregation: str, entity_level: str) -> Path:
    """Return the directory containing metrics for the requested configuration."""
    raw_root = Path(raw_root)
    if aggregation == "10min":
        base = raw_root / "metrics"
    elif aggregation == "hourly":
        base = raw_root / "metrics_hourly"
    elif aggregation == "daily":
        base = raw_root / "metrics_daily"
    else:
        raise ValueError(f"Unknown aggregation level: {aggregation}")
    path = base / entity_level
    if not path.exists():
        raise FileNotFoundError(f"Metrics directory {path} does not exist.")
    return path


def load_time_index(raw_root: Path, aggregation: str) -> pd.DatetimeIndex:
    """Load the canonical timestamp index for the given aggregation."""
    raw_root = Path(raw_root)
    times_dir = raw_root / "times"
    candidates = [
        times_dir / f"{aggregation}.csv",
        times_dir / f"{aggregation}.parquet",
        times_dir / aggregation / "timestamps.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        LOGGER.info("Loading time index from %s", path)
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        timestamp_col = next(
            (col for col in df.columns if "timestamp" in col.lower()), None
        )
        if timestamp_col is None:
            raise ValueError(f"No timestamp column detected in {path}")
        index = pd.to_datetime(df[timestamp_col], utc=True)
        return pd.DatetimeIndex(index, name="timestamp")
    raise FileNotFoundError(f"Unable to locate time index for aggregation {aggregation}.")


def load_weekends_and_holidays(raw_root: Path) -> pd.DataFrame:
    """Load weekend and holiday annotations."""
    path = Path(raw_root) / "weekends_and_holidays.csv"
    if not path.exists():
        raise FileNotFoundError(f"Weekend/holiday file not found: {path}")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.set_index(pd.to_datetime(df["timestamp"], utc=True))
    df = df.drop(columns=["timestamp"])
    return df


def _extract_entity_id(path: Path, df: pd.DataFrame) -> str:
    """Infer entity identifier from CSV contents or file name."""
    for candidate in ["entity_id", "ip_id", "subnet_id", "institution_id", "id"]:
        if candidate in df.columns:
            value = df[candidate].iloc[0]
            df.drop(columns=[candidate], inplace=True)
            return str(value)
    # fallback to prefix of file stem
    return path.stem.split("_")[0]


def _read_metrics_file(path: Path) -> pd.DataFrame:
    """Read a metrics CSV/Parquet file into a DataFrame indexed by timestamp."""
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    timestamp_col = next((col for col in df.columns if col.lower().startswith("time")), None)
    if timestamp_col is None:
        raise ValueError(f"Missing timestamp column in {path}")
    df = df.rename(columns={timestamp_col: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp")
    df = df.sort_index()
    return df


def load_metrics_matrix(
    raw_root: Path,
    aggregation: str,
    entity_level: str,
    max_entities: Optional[int] = None,
    sample_stride: int = 1,
    dropna_threshold: float = 0.0,
    start_timestamp: Optional[str] = None,
    end_timestamp: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.Index]:
    """
    Load metrics into a wide matrix with MultiIndex columns (entity, metric).

    Returns:
        metrics_df: DataFrame indexed by timestamp.
        entity_index: Index describing selected entity identifiers.
    """

    metrics_dir = metrics_directory(raw_root, aggregation, entity_level)
    files = sorted(p for p in metrics_dir.rglob("*") if p.suffix in {".csv", ".gz", ".parquet"} and p.is_file())
    if not files:
        raise FileNotFoundError(f"No metrics files found under {metrics_dir}")

    frames: list[pd.DataFrame] = []
    coverage_records: list[tuple[str, float, pd.DataFrame]] = []
    for path in files:
        try:
            df = _read_metrics_file(path)
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("Failed to read %s: %s", path, exc)
            continue
        entity_id = _extract_entity_id(path, df)
        coverage = df.notna().mean().mean()
        coverage_records.append((entity_id, coverage, df))

    # Filter by coverage threshold
    coverage_records = [record for record in coverage_records if record[1] >= dropna_threshold]
    if not coverage_records:
        raise RuntimeError("No entities satisfied coverage threshold. Consider lowering dropna_threshold.")

    coverage_records.sort(key=lambda item: (-item[1], item[0]))
    if sample_stride > 1:
        coverage_records = coverage_records[::sample_stride]
    if max_entities:
        coverage_records = coverage_records[:max_entities]

    selected_entities: list[str] = []
    for entity_id, _, df in coverage_records:
        if start_timestamp or end_timestamp:
            df = df.loc[start_timestamp:end_timestamp]  # pandas handles None bounds
        df = ensure_datetime_index(df)
        selected_entities.append(entity_id)
        df.columns = pd.MultiIndex.from_product([[entity_id], df.columns], names=["entity", "metric"])
        frames.append(df)

    if not frames:
        raise RuntimeError("No entity frames were constructed. Check raw data layout.")

    metrics_df = pd.concat(frames, axis=1).sort_index()
    # Remove duplicate columns (can happen if metrics repeated across files)
    metrics_df = metrics_df.loc[:, ~metrics_df.columns.duplicated()]
    metrics_df = metrics_df.sort_index(axis=1)
    entity_index = pd.Index(selected_entities, name="entity")
    LOGGER.info("Constructed metrics matrix with %d entities and %d metrics per entity.", len(entity_index), metrics_df.shape[1] // max(len(entity_index), 1))
    return metrics_df, entity_index


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write DataFrame to parquet with consistent settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow")
    LOGGER.info("Saved DataFrame to %s", path)

