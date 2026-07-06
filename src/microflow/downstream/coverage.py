r"""Conformal coverage reporting: Clopper-Pearson CIs, abstention curve, set sizes.

These are the *reported* metrics for every conformal result (``v6_03 §4.6``):
marginal coverage; per-cohort empirical coverage with exact (Clopper-Pearson)
binomial CIs; the abstention curve (fraction of non-singleton sets vs target
coverage — the clinically operational metric); and the set-size distribution.

Under leave-one-cohort-out CV the held-out cohort is OOD, so per-cohort coverage
is a *diagnostic of cohort-shift severity*, not a marginal guarantee (the E1
honesty correction; carried on ``ConformalPredictionSet.coverage_kind``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta as _beta

from microflow.concepts.prediction import ConformalPredictionSet
from microflow.downstream.conformal import (
    ConformalMethod,
    calibrate_split_conformal,
    empirical_coverage,
    predict_conformal_sets,
)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    r"""Exact (Clopper-Pearson) binomial confidence interval for k successes in n."""
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(_beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def abstention_rate(prediction_sets: list[ConformalPredictionSet]) -> float:
    r"""Fraction of prediction sets that are *not* singletons (size != 1)."""
    if not prediction_sets:
        return 0.0
    return float(np.mean([ps.is_abstain for ps in prediction_sets]))


def set_size_distribution(prediction_sets: list[ConformalPredictionSet]) -> dict[int, int]:
    r"""Histogram of prediction-set sizes (0 = empty, 1 = confident, >=2 = ambiguous)."""
    return dict(Counter(ps.set_size for ps in prediction_sets))


@dataclass(frozen=True)
class PerCohortCoverage:
    cohort: str
    n: int
    n_covered: int
    coverage: float
    ci_low: float
    ci_high: float


def per_cohort_coverage(
    prediction_sets: list[ConformalPredictionSet],
    y_true: list[str],
    cohort_labels: list[str],
    *,
    ci_alpha: float = 0.05,
) -> list[PerCohortCoverage]:
    r"""Empirical coverage with Clopper-Pearson CIs, per cohort."""
    rows: list[PerCohortCoverage] = []
    by_cohort: dict[str, list[int]] = {}
    for ps, y, c in zip(prediction_sets, y_true, cohort_labels, strict=True):
        by_cohort.setdefault(c, []).append(int(y in ps.prediction_set))
    for c, hits in sorted(by_cohort.items()):
        n, k = len(hits), int(sum(hits))
        lo, hi = clopper_pearson(k, n, alpha=ci_alpha)
        rows.append(PerCohortCoverage(c, n, k, k / n, lo, hi))
    return rows


def abstention_curve(
    *,
    model: object,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    X_test: pd.DataFrame,
    y_test: list[str],
    alphas: tuple[float, ...] = (0.05, 0.1, 0.2),
    method: ConformalMethod = "auto",
) -> pd.DataFrame:
    r"""For each target miscoverage alpha: empirical coverage and abstention rate.

    Recalibrates split-conformal at each alpha (the curve is over target
    coverage 1-alpha). Returns columns ``[alpha, target_coverage,
    empirical_coverage, abstention_rate]``.
    """
    records: list[dict[str, float]] = []
    for a in alphas:
        cal = calibrate_split_conformal(
            model=model, X_cal=X_cal, y_cal=y_cal, alpha=a, method=method
        )
        sets = predict_conformal_sets(model=model, calibration=cal, X_test=X_test)
        cov = empirical_coverage(prediction_sets=sets, y_true=y_test, by_class=False)
        records.append(
            {
                "alpha": a,
                "target_coverage": 1 - a,
                "empirical_coverage": float(cov),  # type: ignore[arg-type]
                "abstention_rate": abstention_rate(sets),
            }
        )
    return pd.DataFrame.from_records(records)
