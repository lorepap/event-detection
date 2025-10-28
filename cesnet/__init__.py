"""
Core package for graph-enhanced incident detection on CESNET-TimeSeries24.

The package exposes modular components for dataset IO, preprocessing, feature
engineering, graph construction, unsupervised community-based detection, and
supervised validation. Each submodule is designed for reuse within the
experiments runner and external notebooks.
"""

from __future__ import annotations

import logging
from typing import Optional


__all__ = [
    "configure_logging",
    "__version__",
]


__version__ = "0.1.0"


def configure_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Configure package-wide logging settings."""
    handlers = []
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    handlers.append(stream_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), handlers=handlers, force=True)

