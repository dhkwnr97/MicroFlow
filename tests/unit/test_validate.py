"""validate(): each check fires on the problem it describes and stays quiet on clean data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from microflow.io.profiles import ProfileSet
from microflow.io.validate import Issue, has_errors, validate


def make(X, *, samples=None, fids=None, source=None) -> ProfileSet:
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    s = (
        samples
        if samples is not None
        else pd.DataFrame({"group": ["a"] * n}, index=[f"S{i}" for i in range(n)])
    )
    f = pd.DataFrame({"feature_id": fids or [f"f{j}" for j in range(p)]})
    return ProfileSet(s, f, X, source or {})


def codes(issues: list[Issue]) -> set[str]:
    return {i.code for i in issues}


def rich_profile(n=4, p=20, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.random((n, p)) + 0.01
    return X / X.sum(1, keepdims=True)


def test_clean_profile_has_no_issues():
    issues = validate(make(rich_profile()))
    assert issues == []
    assert not has_errors(issues)


def test_negative_and_non_finite():
    prof = make(rich_profile())
    prof.X[0, 0] = -0.1  # ProfileSet refuses these at construction; mutate afterwards
    prof.X[1, 1] = np.nan
    issues = validate(prof)
    assert {"negative_values", "non_finite_values"} <= codes(issues)
    assert has_errors(issues)
    neg = next(i for i in issues if i.code == "negative_values")
    assert "S0" in neg.message and neg.suggestion


def test_row_sum_above_one_and_empty():
    X = rich_profile()
    X[0] *= 2.0
    X[1] = 0.0
    issues = validate(make(X))
    assert {"row_sum_above_one", "empty_samples"} <= codes(issues)
    sev = {i.code: i.severity for i in issues}
    assert sev["row_sum_above_one"] == "error"
    assert sev["empty_samples"] == "warning"  # empty samples are excluded, not fatal


def test_duplicate_ids():
    s = pd.DataFrame({"g": ["a"] * 4}, index=["A", "A", "B", "C"])
    issues = validate(make(rich_profile(), samples=s, fids=[f"f{j}" for j in range(19)] + ["f0"]))
    assert {"duplicate_sample_ids", "duplicate_feature_ids"} <= codes(issues)


def test_warnings_unobserved_sparse_metadata():
    X = rich_profile()
    X[:, 5] = 0.0
    X[2, 10:] = 0.0
    X[2] /= X[2].sum()
    s = pd.DataFrame({"g": ["a", "b", np.nan, "a"]}, index=[f"S{i}" for i in range(4)])
    issues = validate(make(X, samples=s))
    c = codes(issues)
    assert {"unobserved_features", "low_richness_samples", "missing_metadata"} <= c
    assert not has_errors(issues)
    empty_meta = make(rich_profile(), samples=pd.DataFrame(index=[f"S{i}" for i in range(4)]))
    assert "missing_metadata" in codes(validate(empty_meta))


def test_scale_and_reader_warnings():
    src = {
        "value_scale": "percent",
        "scale_inferred": True,
        "raw_max_value": 45.0,
        "warnings": ["2 sample(s) in the metadata have no profile (e.g. X) and were ignored."],
        "metadata": {"n_missing_metadata": 0},
    }
    issues = validate(make(rich_profile(), source=src))
    assert {"percent_scale", "reader_warning"} <= codes(issues)
    assert "missing_metadata" not in codes(issues)
    assert codes(validate(make(rich_profile(), source=src), include_reader_warnings=False)) == {
        "percent_scale"
    }
    known = {"value_scale": "percent", "scale_inferred": False}
    assert "percent_scale" not in codes(validate(make(rich_profile(), source=known)))
    counts = {"value_scale": "counts", "scale_inferred": True}
    assert "counts_scale" in codes(validate(make(rich_profile(), source=counts)))


def test_high_unclassified():
    s = pd.DataFrame(
        {"g": ["a"] * 4, "unclassified_fraction": [0.1, 0.7, 0.2, 0.0]},
        index=[f"S{i}" for i in range(4)],
    )
    issues = validate(make(rich_profile() * 0.5, samples=s))
    assert "high_unclassified" in codes(issues)


def test_messages_are_plain_language():
    X = rich_profile()
    X[0] *= 3
    for i in validate(make(X)):
        assert i.message[0].isupper() or i.message[0].isdigit()
        assert "Traceback" not in i.message and i.suggestion
