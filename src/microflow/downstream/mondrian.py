r"""Mondrian-by-cohort conformal — the v6 default conditional-coverage mechanism.

Compute a separate split-conformal quantile within each cohort present in
calibration (Boström 2015; Vovk). This gives near-cohort-conditional coverage
for cohorts *seen in calibration*. Cohorts too small for a meaningful quantile
(``n < ceil(1/alpha)``), and any cohort unseen at test time, fall back to a
pooled calibration. Builds directly on the exact split-conformal core in
``downstream/conformal.py`` (the finite-sample quantile is reused per cohort).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from microflow.concepts.prediction import ConformalPredictionSet
from microflow.downstream.conformal import (
    ConformalCalibration,
    ConformalMethod,
    calibrate_split_conformal,
    predict_conformal_sets,
)


@dataclass(frozen=True)
class MondrianCalibration:
    """Per-cohort split-conformal quantiles plus a pooled fallback."""

    per_cohort: dict[str, ConformalCalibration]
    pooled: ConformalCalibration
    alpha: float
    method: ConformalMethod


def calibrate_mondrian(
    *,
    model: object,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    cohort_cal: np.ndarray,
    alpha: float = 0.1,
    method: ConformalMethod = "auto",
) -> MondrianCalibration:
    r"""Calibrate one quantile per cohort (+ a pooled fallback for small/unseen cohorts)."""
    min_n = int(np.ceil(1.0 / alpha))
    pooled = calibrate_split_conformal(
        model=model,
        X_cal=X_cal,
        y_cal=y_cal,
        alpha=alpha,
        method=method,
        coverage_interpretation="per_cohort_diagnostic",
    )
    per_cohort: dict[str, ConformalCalibration] = {}
    cohorts = np.asarray(cohort_cal)
    for c in np.unique(cohorts):
        mask = cohorts == c
        if int(mask.sum()) < min_n:
            continue  # too small for a meaningful per-cohort quantile -> pooled fallback
        per_cohort[str(c)] = calibrate_split_conformal(
            model=model,
            X_cal=X_cal.iloc[mask],
            y_cal=np.asarray(y_cal)[mask],
            alpha=alpha,
            method=method,
            coverage_interpretation="per_cohort_diagnostic",
        )
    return MondrianCalibration(per_cohort=per_cohort, pooled=pooled, alpha=alpha, method=method)


def predict_mondrian_sets(
    *,
    model: object,
    calibration: MondrianCalibration,
    X_test: pd.DataFrame,
    cohort_test: np.ndarray,
    sample_ids: list[str] | None = None,
) -> list[ConformalPredictionSet]:
    r"""Predict sets using each test sample's *own cohort* quantile (pooled if unseen)."""
    if sample_ids is None:
        sample_ids = [str(idx) for idx in X_test.index]
    cohorts = np.asarray(cohort_test)
    out: list[ConformalPredictionSet | None] = [None] * len(X_test)
    for c in np.unique(cohorts):
        idx = np.flatnonzero(cohorts == c)
        cal = calibration.per_cohort.get(str(c), calibration.pooled)
        sub_sets = predict_conformal_sets(
            model=model,
            calibration=cal,
            X_test=X_test.iloc[idx],
            sample_ids=[sample_ids[i] for i in idx],
        )
        for local_i, global_i in enumerate(idx):
            out[global_i] = sub_sets[local_i]
    assert all(s is not None for s in out)
    return [s for s in out if s is not None]
