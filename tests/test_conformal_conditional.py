r"""Cohort-conditional conformal: Mondrian + weighted + coverage reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from microflow.downstream.conformal import empirical_coverage
from microflow.downstream.coverage import (
    abstention_curve,
    clopper_pearson,
    per_cohort_coverage,
)
from microflow.downstream.mondrian import calibrate_mondrian, predict_mondrian_sets
from microflow.downstream.weighted import calibrate_weighted, predict_weighted_sets


def _fitted_setup() -> dict[str, object]:
    rng = np.random.default_rng(0)
    n = 900
    X = rng.normal(size=(n, 5))
    logits = X @ np.array([1.5, -1.0, 0.5, 0.0, 0.0])
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    cohort = rng.choice(["c1", "c2", "c3"], size=n)

    tr, cal, te = slice(0, 300), slice(300, 600), slice(600, 900)
    clf = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
    clf._microflow_class_labels = ("0", "1")  # type: ignore[attr-defined]
    return {
        "clf": clf,
        "X_cal": pd.DataFrame(X[cal]),
        "y_cal": y[cal],
        "cohort_cal": cohort[cal],
        "X_test": pd.DataFrame(X[te]),
        "y_test": [str(v) for v in y[te]],
        "cohort_test": cohort[te],
    }


def test_mondrian_coverage_near_target() -> None:
    s = _fitted_setup()
    mond = calibrate_mondrian(
        model=s["clf"], X_cal=s["X_cal"], y_cal=s["y_cal"], cohort_cal=s["cohort_cal"], alpha=0.1
    )
    assert set(mond.per_cohort) <= {"c1", "c2", "c3"}
    sets = predict_mondrian_sets(
        model=s["clf"], calibration=mond, X_test=s["X_test"], cohort_test=s["cohort_test"]
    )
    cov = float(empirical_coverage(prediction_sets=sets, y_true=s["y_test"]))  # type: ignore[arg-type]
    assert 0.82 <= cov <= 0.98  # ~0.90 target, finite-sample slack
    rows = per_cohort_coverage(sets, s["y_test"], list(s["cohort_test"]))
    assert all(
        r.n > 0 and 0.0 <= r.coverage <= 1.0 and r.ci_low <= r.coverage <= r.ci_high for r in rows
    )


def test_weighted_runs_and_reports_n_eff() -> None:
    s = _fitted_setup()
    wcal = calibrate_weighted(
        model=s["clf"], X_cal=s["X_cal"], y_cal=s["y_cal"], X_target=s["X_test"], alpha=0.1
    )
    assert wcal.n_eff > 0.0
    wsets = predict_weighted_sets(model=s["clf"], calibration=wcal, X_test=s["X_test"])
    cov = float(empirical_coverage(prediction_sets=wsets, y_true=s["y_test"]))  # type: ignore[arg-type]
    assert 0.75 <= cov <= 1.0


def test_clopper_pearson_brackets_point_estimate() -> None:
    lo, hi = clopper_pearson(90, 100)
    assert lo < 0.90 < hi
    assert clopper_pearson(0, 10) == (0.0, pytest.approx(clopper_pearson(0, 10)[1]))
    assert clopper_pearson(10, 10)[1] == 1.0


def test_abstention_curve_monotone_in_alpha() -> None:
    s = _fitted_setup()
    curve = abstention_curve(
        model=s["clf"],
        X_cal=s["X_cal"],
        y_cal=s["y_cal"],
        X_test=s["X_test"],
        y_test=s["y_test"],
        alphas=(0.05, 0.1, 0.2),
    )
    assert len(curve) == 3
    # Higher alpha (lower target coverage) => empirical coverage should not increase.
    assert curve.sort_values("alpha")["empirical_coverage"].is_monotonic_decreasing
