"""Structured logging setup for BharatStock AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path


def setup_logging(log_dir: Path | None = None, level: str | None = None) -> logging.Logger:
    """Configure console + rotating file logging for BharatStock AI."""
    resolved_level = (level or os.getenv("BHARATSTOCK_LOG_LEVEL", "INFO")).upper()
    root_logger = logging.getLogger("bharatstock")
    root_logger.setLevel(getattr(logging, resolved_level, logging.INFO))

    if root_logger.handlers:
        return root_logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "bharatstock_phase1.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger
