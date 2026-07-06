"""Structured logging for MicroFlow.

Provides a top-level :func:`setup_logging` that configures the root
logger with a sane format and level, plus a :func:`get_logger`
convenience.

We keep this thin - the python ``logging`` module is fine for
MicroFlow's needs; no structlog dependency.
"""

from __future__ import annotations

import logging
from typing import Literal

__all__ = ["get_logger", "setup_logging"]


_DEFAULT_FORMAT = "%(asctime)s [%(levelname)5s] %(name)s: %(message)s"


def setup_logging(
    *,
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO",
    fmt: str = _DEFAULT_FORMAT,
) -> None:
    """Configure the root logger. Idempotent."""
    root = logging.getLogger()
    # Drop existing handlers to keep this idempotent across re-runs in notebooks.
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt))
    root.addHandler(handler)
    root.setLevel(getattr(logging, level))


def get_logger(name: str) -> logging.Logger:
    """Return a named logger. Configures root logging on first call."""
    if not logging.getLogger().handlers:
        setup_logging()
    return logging.getLogger(name)
