r"""Likelihood-ratio-weighted conformal under covariate shift (Tibshirani 2019).

When calibration ``P_X`` and a held-out target ``Q_X`` differ (the cohort-shift
case), reweight calibration scores by the density ratio ``w(x) = dQ_X/dP_X``,
estimated from a cohort-membership (domain) classifier:

    w(x) = P(target | x) / P(source | x) * (n_source / n_target),  clipped.

The weighted (1-alpha)-quantile of the calibration scores — with the test
point's own weight included in the normalization and its mass placed at +inf —
is the per-test-point threshold. We report ``n_eff = (sum w)^2 / sum(w^2)``; when
small, weighted CP is untrustworthy and the honest fallback is Mondrian + the
diagnostic (``v6_03 §4.7``, R7).

Scope: implemented for the binary LAC score (the IBD-vs-control default).
APS-weighted is a documented extension.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from microflow.concepts.prediction import ConformalPredictionSet


def fit_domain_classifier(X_source: pd.DataFrame, X_target: pd.DataFrame) -> LogisticRegression:
    r"""P(target | x): a logistic classifier separating source from target covariates."""
    X = pd.concat([X_source, X_target], axis=0).to_numpy()
    y = np.concatenate([np.zeros(len(X_source)), np.ones(len(X_target))])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X, y)
    return clf


def density_ratio(
    clf: LogisticRegression,
    X: pd.DataFrame,
    *,
    n_source: int,
    n_target: int,
    w_clip: tuple[float, float] = (0.05, 20.0),
) -> np.ndarray:
    r"""w(x) = [P(target|x)/P(source|x)] * (n_source/n_target), clipped for stability."""
    p_target = clf.predict_proba(X.to_numpy())[:, 1]
    p_target = np.clip(p_target, 1e-6, 1 - 1e-6)
    w = (p_target / (1.0 - p_target)) * (n_source / max(n_target, 1))
    return np.clip(w, w_clip[0], w_clip[1])


def n_eff(weights: np.ndarray) -> float:
    r"""Kish effective sample size (sum w)^2 / sum(w^2). Small => weighting untrustworthy."""
    w = np.asarray(weights, dtype=np.float64)
    denom = float(np.sum(w**2))
    return float(np.sum(w) ** 2 / denom) if denom > 0 else 0.0


def weighted_conformal_quantile(
    cal_scores: np.ndarray,
    cal_weights: np.ndarray,
    test_weight: float,
    alpha: float,
) -> float:
    r"""Weighted (1-alpha)-quantile of calibration scores; +inf if test mass dominates."""
    order = np.argsort(cal_scores)
    s = np.asarray(cal_scores)[order]
    w = np.asarray(cal_weights, dtype=np.float64)[order]
    total = float(w.sum() + test_weight)
    if total <= 0:
        return float("inf")
    cdf = np.cumsum(w / total)
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    return float(s[idx]) if idx < len(s) else float("inf")


@dataclass(frozen=True)
class WeightedCalibration:
    """Calibration scores + per-sample weights for weighted (LAC) conformal."""

    cal_scores: np.ndarray  # (n_cal,) LAC score of the true label
    cal_weights: np.ndarray  # (n_cal,) density ratios w(x_i)
    clf: LogisticRegression  # the domain classifier (for test weights)
    n_source: int
    n_target: int
    w_clip: tuple[float, float]
    alpha: float
    class_labels: tuple[str, ...]
    n_eff: float


def calibrate_weighted(
    *,
    model: object,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    X_target: pd.DataFrame,
    alpha: float = 0.1,
    w_clip: tuple[float, float] = (0.05, 20.0),
) -> WeightedCalibration:
    r"""Compute LAC calibration scores and density-ratio weights (binary)."""
    proba = np.asarray(model.predict_proba(X_cal), dtype=np.float64)  # type: ignore[attr-defined]
    y = np.asarray(y_cal).astype(np.int64)
    cal_scores = 1.0 - proba[np.arange(len(y)), y]  # LAC: s = 1 - p_true
    clf = fit_domain_classifier(X_cal, X_target)
    weights = density_ratio(clf, X_cal, n_source=len(X_cal), n_target=len(X_target), w_clip=w_clip)
    labels: tuple[str, ...] = getattr(
        model,
        "_microflow_class_labels",
        tuple(str(c) for c in getattr(model, "classes_", range(proba.shape[1]))),
    )
    return WeightedCalibration(
        cal_scores=cal_scores,
        cal_weights=weights,
        clf=clf,
        n_source=len(X_cal),
        n_target=len(X_target),
        w_clip=w_clip,
        alpha=alpha,
        class_labels=labels,
        n_eff=n_eff(weights),
    )


def predict_weighted_sets(
    *,
    model: object,
    calibration: WeightedCalibration,
    X_test: pd.DataFrame,
    sample_ids: list[str] | None = None,
) -> list[ConformalPredictionSet]:
    r"""Per-test-point weighted LAC sets: threshold uses the test point's own weight."""
    if sample_ids is None:
        sample_ids = [str(idx) for idx in X_test.index]
    proba = np.asarray(model.predict_proba(X_test), dtype=np.float64)  # type: ignore[attr-defined]
    test_weights = density_ratio(
        calibration.clf,
        X_test,
        n_source=calibration.n_source,
        n_target=calibration.n_target,
        w_clip=calibration.w_clip,
    )
    labels = calibration.class_labels
    sets: list[ConformalPredictionSet] = []
    for i, sid in enumerate(sample_ids):
        q = weighted_conformal_quantile(
            calibration.cal_scores,
            calibration.cal_weights,
            float(test_weights[i]),
            calibration.alpha,
        )
        scores_i = 1.0 - proba[i]  # LAC per class
        included = tuple(labels[k] for k in range(len(labels)) if scores_i[k] <= q)
        sets.append(
            ConformalPredictionSet(
                sample_id=sid,
                class_labels=labels,
                prediction_set=included,
                alpha=calibration.alpha,
                quantile=float(min(q, 1.0)),
                coverage_kind="per_cohort_diagnostic",
            )
        )
    return sets
