r"""Leave-one-cohort-out (LOCO) cross-validation — the honest cross-cohort split.

The outer loop is hand-written because the cohort-locked split is non-standard:
for each source cohort, train on the pooled remaining cohorts and evaluate on
the held-out cohort. Two anti-leakage rules are enforced here:

  * the cohort identifier is **dropped from the features** before fitting (else
    the model predicts disease via cohort prevalence — forbidden), and
  * only the **held-out cohort's** metric is reported (never AutoGluon's
    internal validation score, which sees stacked-ensemble folds; R15).

AUPRC (average precision) is the headline metric (imbalanced cohorts). The fit
function is pluggable (``fit_autogluon`` or a RandomForest fitter) so the same
loop drives the ``B-AG`` and ``B-RF`` ablation rows.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


@dataclass(frozen=True)
class LOCOFoldResult:
    held_out_cohort: str
    n_train: int
    n_test: int
    auprc: float
    proba: np.ndarray  # (n_test, n_classes) held-out probabilities
    y_true: np.ndarray  # (n_test,) integer labels
    class_labels: tuple[str, ...]
    test_index: tuple[str, ...]  # held-out sample ids


def loco_cv(
    df: pd.DataFrame,
    *,
    label: str,
    cohort_col: str,
    fit_predict: Callable[[pd.DataFrame, np.ndarray, tuple[str, ...]], object],
    positive_label: str,
    source_cohorts: Sequence[str] | None = None,
) -> list[LOCOFoldResult]:
    r"""Run LOCO CV; return one :class:`LOCOFoldResult` per held-out cohort.

    Args:
        df: rows = samples (index = sample ids), columns = features + ``label`` +
            ``cohort_col``. Feature columns are everything except ``label`` and
            ``cohort_col``.
        label: target column name.
        cohort_col: cohort identifier column (used for the split + dropped from X).
        fit_predict: ``(X_train, y_train_int, class_labels) -> fitted model`` with
            ``predict_proba`` aligned to ``class_labels``. Wrap ``fit_autogluon``
            or ``fit_random_forest``.
        positive_label: the class treated as positive for AUPRC.
        source_cohorts: which cohorts to hold out (default: all cohorts in ``df``).

    Returns:
        One result per held-out cohort.
    """
    feature_cols = [c for c in df.columns if c not in {label, cohort_col}]
    class_labels = tuple(sorted(str(c) for c in df[label].unique()))
    label_to_int = {c: i for i, c in enumerate(class_labels)}
    pos_idx = label_to_int[positive_label]
    cohorts = (
        source_cohorts
        if source_cohorts is not None
        else sorted(df[cohort_col].astype(str).unique())
    )

    results: list[LOCOFoldResult] = []
    for held_out in cohorts:
        is_test = df[cohort_col].astype(str) == str(held_out)
        train, test = df[~is_test], df[is_test]
        if train.empty or test.empty:
            continue
        X_train = train[feature_cols]  # cohort col excluded (anti-leakage)
        y_train = np.array([label_to_int[str(v)] for v in train[label]])
        model = fit_predict(X_train, y_train, class_labels)
        proba = np.asarray(model.predict_proba(test[feature_cols]), dtype=np.float64)  # type: ignore[attr-defined]
        y_test = np.array([label_to_int[str(v)] for v in test[label]])
        auprc = float(average_precision_score((y_test == pos_idx).astype(int), proba[:, pos_idx]))
        results.append(
            LOCOFoldResult(
                held_out_cohort=str(held_out),
                n_train=len(train),
                n_test=len(test),
                auprc=auprc,
                proba=proba,
                y_true=y_test,
                class_labels=class_labels,
                test_index=tuple(str(i) for i in test.index),
            )
        )
    return results
