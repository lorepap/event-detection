"""Preprocessing utilities for CESNET time series."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from .utils import ensure_datetime_index


LOGGER = logging.getLogger(__name__)


def align_to_time_index(df: pd.DataFrame, time_index: pd.DatetimeIndex, freq: str) -> pd.DataFrame:
    """Align dataframe to canonical timestamp grid, inserting missing rows."""
    df = ensure_datetime_index(df)
    df = df.sort_index()
    df = df.reindex(time_index)
    df = df.asfreq(freq)
    return df


def annotate_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Attach gap metadata to DataFrame attributes for downstream analysis."""
    if "gap_mask" not in df.attrs:
        gap_mask = df.isna()
        gap_fraction = gap_mask.sum() / len(df) if len(df) else 0
        df.attrs["gap_mask"] = gap_mask
        df.attrs["gap_fraction"] = gap_fraction.to_dict() if hasattr(gap_fraction, "to_dict") else gap_fraction
    LOGGER.info("Annotated gaps: %.2f%% missing values overall.", float(df.isna().mean().mean()) * 100)
    return df


def impute(df: pd.DataFrame, strategy: str = "forward_fill", seasonal_period: int = 144) -> pd.DataFrame:
    """Impute missing values according to requested strategy."""
    df = df.copy()
    if strategy == "none":
        return df
    if strategy == "forward_fill":
        return df.ffill(limit=seasonal_period).bfill(limit=seasonal_period)
    if strategy == "seasonal_mean":
        return _impute_seasonal_mean(df, seasonal_period)
    if strategy == "kalman":
        return _impute_kalman(df)
    raise ValueError(f"Unsupported imputation strategy: {strategy}")


def _impute_seasonal_mean(df: pd.DataFrame, seasonal_period: int) -> pd.DataFrame:
    """Impute missing values using seasonal averages within the day cycle."""
    df = ensure_datetime_index(df)
    group_index = ((df.index.hour * 60) + df.index.minute) // (1440 // seasonal_period)
    seasonal_means = df.groupby(group_index).transform("mean")
    imputed = df.copy()
    imputed[df.isna()] = seasonal_means[df.isna()]
    # Fallback to global mean when seasonal slots are missing
    imputed = imputed.fillna(df.mean())
    LOGGER.debug("Seasonal mean imputation complete.")
    return imputed


def _impute_kalman(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Kalman smoothing using pykalman if available; fallback to time interpolation."""
    try:
        from pykalman import KalmanFilter  # type: ignore

        imputed = df.copy()
        for column in imputed.columns:
            series = imputed[column]
            mask = series.isna()
            if not mask.any():
                continue
            initial_state = series.dropna().iloc[0]
            kf = KalmanFilter(transition_matrices=[1], observation_matrices=[1], initial_state_mean=initial_state)
            filled = series.copy()
            values = series.fillna(0.0).to_numpy()
            state_means, _ = kf.smooth(values)
            filled.loc[mask] = state_means.flatten()[mask.to_numpy()]
            imputed[column] = filled
        LOGGER.debug("Kalman smoothing applied via pykalman.")
        return imputed
    except Exception:  # pylint: disable=broad-except
        LOGGER.warning("Kalman libraries unavailable; using time interpolation fallback.")
        return df.interpolate(method="time").ffill().bfill()

