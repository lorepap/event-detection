"""Feature engineering for CESNET incident detection."""

from __future__ import annotations

import logging
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from pandas import MultiIndex

from .utils import multiindex_columns


LOGGER = logging.getLogger(__name__)


def build_feature_matrix(
    metrics_df: pd.DataFrame,
    windows: Sequence[int] = (6, 12, 72),
    include_deltas: bool = True,
    include_pct_change: bool = True,
    include_zscore: bool = True,
    include_stl_residual: bool = True,
    stl_period: int = 144,
    robust_scaler: bool = True,
    clip_zscore: Optional[float] = 6.0,
    entity_index: Optional[pd.Index] = None,
) -> pd.DataFrame:
    """Compute augmented feature set for each entity and metric."""
    if not isinstance(metrics_df.columns, MultiIndex):
        raise ValueError("metrics_df must have MultiIndex columns (entity, metric).")

    entities = metrics_df.columns.get_level_values("entity").unique()
    metrics = metrics_df.columns.get_level_values("metric").unique()

    feature_frames: list[pd.DataFrame] = []

    # Raw baseline features
    raw = metrics_df.copy()
    raw.columns = multiindex_columns(entities, metrics, "raw")
    feature_frames.append(raw)

    if include_deltas:
        deltas = metrics_df.groupby(level="entity", axis=1).diff()
        deltas.columns = multiindex_columns(entities, metrics, "delta")
        feature_frames.append(deltas)

    if include_pct_change:
        pct = metrics_df.groupby(level="entity", axis=1).pct_change().replace([np.inf, -np.inf], np.nan)
        pct.columns = multiindex_columns(entities, metrics, "pct_change")
        feature_frames.append(pct)

    if include_zscore:
        feature_frames.extend(
            _rolling_zscores(metrics_df, entities, metrics, windows, clip_value=clip_zscore)
        )

    if windows:
        for window in windows:
            roll_mean = _apply_per_entity(metrics_df, entities, lambda x: x.rolling(window=window, min_periods=1).mean())
            roll_mean.columns = multiindex_columns(entities, metrics, f"rollmean_w{window}")
            roll_std = _apply_per_entity(metrics_df, entities, lambda x: x.rolling(window=window, min_periods=1).std())
            roll_std.columns = multiindex_columns(entities, metrics, f"rollstd_w{window}")
            feature_frames.extend([roll_mean, roll_std])

    if include_stl_residual:
        residuals = _stl_residuals(metrics_df, stl_period=stl_period)
        residuals.columns = multiindex_columns(entities, metrics, "stl_residual")
        feature_frames.append(residuals)

    feature_df = pd.concat(feature_frames, axis=1)
    feature_df = feature_df.sort_index(axis=1)

    if robust_scaler:
        feature_df = apply_robust_scaling(feature_df, group_level="entity")

    feature_df.attrs["entity_index"] = entity_index
    LOGGER.info("Feature matrix built with %d columns.", feature_df.shape[1])
    return feature_df


def apply_robust_scaling(df: pd.DataFrame, group_level: str = "entity") -> pd.DataFrame:
    """Apply median/IQR scaling per entity to reduce sensitivity to outliers."""
    scaled = df.copy()
    for entity in df.columns.get_level_values(group_level).unique():
        cols = df.loc[:, entity]
        median = cols.median()
        iqr = cols.quantile(0.75) - cols.quantile(0.25)
        iqr = iqr.replace(0, 1.0).fillna(1.0)
        scaled.loc[:, entity] = (cols - median) / iqr
    scaled = scaled.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return scaled


def _stl_residuals(df: pd.DataFrame, stl_period: int) -> pd.DataFrame:
    """Compute STL decomposition residuals for each entity/metric pair."""
    try:
        from statsmodels.tsa.seasonal import STL  # type: ignore
    except ImportError:
        LOGGER.warning("statsmodels not available; STL residuals degraded to high-pass filter.")
        return df - df.rolling(window=stl_period, min_periods=1).mean()

    residual_frames = []
    for column in df.columns:
        series = df[column].astype(float)
        if series.isna().all():
            residual_frames.append(series)
            continue
        filled = series.interpolate(method="time").ffill().bfill()
        stl = STL(filled, period=stl_period, robust=True)
        result = stl.fit()
        residual = result.resid
        residual_frames.append(residual.reindex(series.index))
    residual_df = pd.concat(residual_frames, axis=1)
    residual_df.columns = df.columns
    return residual_df


def _apply_per_entity(df: pd.DataFrame, entities: Sequence[str], func) -> pd.DataFrame:
    """Apply function per entity and stitch MultiIndex columns back together."""
    pieces = []
    for entity in entities:
        sub = df.xs(entity, axis=1, level="entity")
        result = func(sub)
        result.columns = pd.MultiIndex.from_product([[entity], result.columns], names=["entity", "metric"])
        pieces.append(result)
    return pd.concat(pieces, axis=1).sort_index(axis=1)


def _rolling_zscores(
    df: pd.DataFrame,
    entities: Sequence[str],
    metrics: Sequence[str],
    windows: Sequence[int],
    clip_value: Optional[float],
) -> list[pd.DataFrame]:
    """Compute rolling z-scores for each window."""
    z_frames: list[pd.DataFrame] = []
    for window in windows:
        result = _apply_per_entity(
            df,
            entities,
            lambda x: (x - x.rolling(window=window, min_periods=1).mean()) / x.rolling(window=window, min_periods=1).std(),
        )
        result.columns = multiindex_columns(entities, metrics, f"zscore_w{window}")
        result = result.replace([np.inf, -np.inf], np.nan)
        if clip_value is not None:
            result = result.clip(lower=-clip_value, upper=clip_value)
        z_frames.append(result)
    return z_frames
