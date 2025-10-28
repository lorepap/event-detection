"""Utility helpers for the CESNET pipeline."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence, Tuple

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)


def set_deterministic_seed(seed: int = 1337) -> None:
    """Seed common RNGs to improve reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
    except Exception:  # torch optional
        pass


def ensure_directory(path: Path) -> Path:
    """Create directory if it does not exist and return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def chunked(iterable: Sequence | Iterable, chunk_size: int) -> Iterator[Tuple]:
    """Yield fixed-size chunks from ``iterable``."""
    iterator = iter(iterable)
    while True:
        chunk = tuple(next(iterator, None) for _ in range(chunk_size))
        chunk = tuple(x for x in chunk if x is not None)
        if not chunk:
            break
        yield chunk


def ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DataFrame index is a DatetimeIndex."""
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index, utc=True)
    return df


def multiindex_columns(entities: Sequence[str], metrics: Sequence[str], suffix: str) -> pd.MultiIndex:
    """Return a columns MultiIndex with (entity, metric, suffix) layout."""
    return pd.MultiIndex.from_product([entities, metrics, [suffix]], names=["entity", "metric", "feature"])


@dataclass(slots=True)
class LatencyBenchmarkResult:
    batch_size: int
    horizon_minutes: int
    runtime_seconds: float
    target_seconds: float

    @property
    def meets_target(self) -> bool:
        return self.runtime_seconds <= self.target_seconds

