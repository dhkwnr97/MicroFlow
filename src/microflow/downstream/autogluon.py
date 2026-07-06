"""Alias module: ``microflow.downstream.autogluon`` -> the AutoGluon downstream.

The canonical implementation lives in :mod:`microflow.downstream.automl`; this
thin re-export provides the intuitive ``microflow.downstream.autogluon`` path.
"""

from __future__ import annotations

from microflow.downstream.automl import (
    AutoGluonClassifier,
    AutoGluonOutcome,
    fit_autogluon,
)

__all__ = ["AutoGluonClassifier", "AutoGluonOutcome", "fit_autogluon"]
