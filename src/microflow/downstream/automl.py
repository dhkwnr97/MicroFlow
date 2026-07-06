r"""AutoGluon-Tabular downstream classifier (replaces FlaML at v6).

The OpenML AutoML Benchmark 2023 places AutoGluon at average rank 1.95 vs FLAML
5.33; its automated multi-layer stack-ensembling is what helps a heterogeneous
cross-cohort tabular problem generalize. Bounded by ``presets="good_quality"``
and ``time_limit`` (Occam); ``best_quality`` is reserved for the final Colab
figure. Single model family — no TabPFN (removed at review); the RandomForest
row (``downstream/baseline_rf.py``) is the simple-model comparison.

AutoGluon's ``TabularPredictor`` does not expose the sklearn ``predict_proba`` +
``_microflow_class_labels`` shape the conformal / SHAP layers expect, so
:class:`AutoGluonClassifier` adapts it: ``predict_proba(X)`` returns an
``(n, n_classes)`` array with columns in ``class_labels`` order, and
``_microflow_class_labels`` / ``classes_`` are attached. Downstream code stays
oblivious to the model source.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["AutoGluonClassifier", "AutoGluonOutcome", "fit_autogluon"]


class AutoGluonClassifier:
    """sklearn-shaped adapter over a fitted AutoGluon ``TabularPredictor``."""

    def __init__(self, predictor: Any, class_labels: tuple[str, ...]) -> None:
        self._predictor = predictor
        self._microflow_class_labels = class_labels
        self.classes_ = np.array(class_labels)
    
    @property
    def class_labels(self) -> tuple[str, ...]:
        return self._microflow_class_labels

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """``(n, n_classes)`` probabilities, columns ordered as ``class_labels``."""
        proba_df = self._predictor.predict_proba(X)
        if isinstance(proba_df, pd.Series):  # some binary paths return a Series
            proba_df = proba_df.to_frame()
        # Reindex to the canonical class order (AutoGluon keys columns by label).
        cols = [c for c in self._microflow_class_labels]
        return proba_df.reindex(columns=cols).to_numpy(dtype=np.float64)

    @property
    def predictor(self) -> Any:
        return self._predictor


@dataclass(frozen=True)
class AutoGluonOutcome:
    """AutoGluon fit result + provenance for the manifest."""

    classifier: AutoGluonClassifier
    class_labels: tuple[str, ...]
    eval_metric: str
    presets: str
    time_limit: int
    fit_seconds: float
    leaderboard: pd.DataFrame


def fit_autogluon(
    train_df: pd.DataFrame,
    *,
    label: str = "disease",
    eval_metric: str = "average_precision",  # AUPRC; imbalanced-cohort appropriate
    problem_type: str = "binary",
    presets: str = "good_quality",
    time_limit: int = 900,
    seed: int = 20260514,
) -> AutoGluonOutcome:
    r"""Fit AutoGluon on ``train_df`` (features + the ``label`` column).

    The caller is responsible for excluding the cohort identifier from
    ``train_df`` (anti-leakage; cohort is used only for the conformal diagnostic).

    Raises:
        ImportError: AutoGluon is not installed.
        ValueError: the label column is missing.
    """
    if label not in train_df.columns:
        raise ValueError(f"fit_autogluon: label column {label!r} not in train_df.")
    try:
        from autogluon.tabular import TabularPredictor
    except ImportError as exc:  # pragma: no cover
        raise ImportError("fit_autogluon requires autogluon.tabular (a core dependency).") from exc

    class_labels = tuple(sorted(str(c) for c in train_df[label].unique()))
    start = time.perf_counter()
    predictor = TabularPredictor(
        label=label,
        eval_metric=eval_metric,
        problem_type=problem_type,
    ).fit(
        train_df,
        presets=presets,
        time_limit=time_limit,
        dynamic_stacking="auto",  # guards against stack-ensemble leakage (R15)
        calibrate_decision_threshold="auto",
        num_gpus=0,  # the downstream stays CPU; GPU is the [generative] module only
    )
    elapsed = time.perf_counter() - start
    return AutoGluonOutcome(
        classifier=AutoGluonClassifier(predictor, class_labels),
        class_labels=class_labels,
        eval_metric=eval_metric,
        presets=presets,
        time_limit=time_limit,
        fit_seconds=elapsed,
        leaderboard=predictor.leaderboard(),
    )
