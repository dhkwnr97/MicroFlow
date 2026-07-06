r"""RandomForest — the "strong simple model" honesty baseline row (B-RF).

Finding 1 (Mu/Tang/Chen 2025; Topcuoglu 2020): complex models do not reliably
beat classical baselines on microbiome prediction. So the manuscript always
carries a RandomForest row alongside AutoGluon. The fitted classifier exposes
the same shape the conformal / SHAP layers expect: ``predict_proba`` in
``classes_`` order plus a ``_microflow_class_labels`` attribute.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def fit_random_forest(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    class_labels: tuple[str, ...],
    n_estimators: int = 500,
    seed: int = 20260514,
) -> RandomForestClassifier:
    r"""Fit a class-balanced RandomForest baseline.

    Args:
        X: feature matrix (PhILR balances + transport-flow features).
        y: integer-encoded labels indexing ``class_labels``.
        class_labels: ordered string labels (attached as ``_microflow_class_labels``).

    Returns:
        A fitted ``RandomForestClassifier`` whose ``predict_proba`` columns align
        to ``classes_`` (= the integer codes), with ``_microflow_class_labels`` set.
    """
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X, np.asarray(y).astype(np.int64))
    clf._microflow_class_labels = class_labels  # type: ignore[attr-defined]
    return clf
