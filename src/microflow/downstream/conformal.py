r"""Split-conformal prediction wrapping (v5: LAC for binary, APS for multi-class).

Implements the split-conformal recipe from Vovk, Gammerman, & Shafer (2005)
with the v5-specified non-conformity scores:

* **Binary classification (n_classes == 2)**: LAC score
  :math:`s(x, y) = 1 - \\hat p_y(x)`. Lowest-probability label is the most
  non-conforming.
* **Multi-class (n_classes >= 3)**: APS (Adaptive Prediction Sets) score
  of Romano, Sesia & Candes (NeurIPS 2020). Sort class probabilities in
  decreasing order; the APS score for a label is the cumulative probability
  mass up to and including that label. APS gives better conditional
  coverage than LAC under heavy class skew.

Marginal coverage guarantee (under exchangeability):
:math:`P\\bigl(y \\in \\hat C(x)\\bigr) \\ge 1 - \\alpha`.

Per v5_08 section M4.3 (the E1 audit correction), per-cohort empirical
coverage is reported as **a diagnostic of cohort-shift severity, not a
guarantee** under leave-one-cohort-out CV. The :class:`ConformalCalibration`
dataclass carries a ``coverage_interpretation`` field that downstream
report-generation code uses to label any coverage statistic with the
correct interpretation.

We *intentionally* do not use ``mapie``'s ``MapieClassifier`` here - direct
implementation gives full control over the ``coverage_interpretation``
propagation and the LAC/APS dispatch, and avoids version-pin friction with
mapie's evolving API. The math is identical.

References:
    Vovk et al. 2005, "Algorithmic Learning in a Random World" sec 2.3.
    Romano, Sesia & Candes, NeurIPS 2020, "Classification with Valid and
        Adaptive Coverage" (APS).
    Angelopoulos & Bates 2023, gentle introduction.
    v5_08 section M4.3 - the cohort-shift caveat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from microflow.concepts.prediction import (
    ConformalPredictionSet,
    CoverageInterpretation,
)
from microflow.errors import ConformalCalibrationError

__all__ = [
    "ConformalCalibration",
    "ConformalMethod",
    "calibrate_split_conformal",
    "empirical_coverage",
    "predict_conformal_sets",
]


ConformalMethod = Literal["lac", "aps", "auto"]
r"""Non-conformity score family.

* ``"lac"`` -- :math:`s(x, y) = 1 - \\hat p_y(x)` (Vovk 2005 / Lei et al. 2018).
* ``"aps"`` -- Adaptive Prediction Sets (Romano et al. 2020).
* ``"auto"`` -- LAC if ``n_classes == 2`` else APS (v5 default)."""


@dataclass(frozen=True)
class ConformalCalibration:
    r"""Output of :func:`calibrate_split_conformal`.

    Attributes:
        alpha: Target miscoverage in (0, 1).
        quantile: Empirical (1 - alpha)-quantile of non-conformity scores
            on the calibration fold. Used as the prediction-set threshold.
        n_calibration: Size of the calibration fold.
        class_labels: Class names in the order matching predicted probabilities.
        method: Non-conformity score family used ("lac" or "aps").
        coverage_interpretation: Label that consumers must use when
            reporting empirical coverage. Set to ``"marginal"`` under
            exchangeable train/cal/test and to ``"per_cohort_diagnostic"``
            under leave-one-cohort-out CV (v5_08 section M4.3).
    """

    alpha: float
    quantile: float
    n_calibration: int
    class_labels: tuple[str, ...]
    method: Literal["lac", "aps"] = "lac"
    coverage_interpretation: CoverageInterpretation = "marginal"


def _check_min_calibration_size(n: int, alpha: float) -> None:
    r"""The split-conformal quantile is meaningful only when ``n >= ceil(1/alpha)``."""
    minimum = int(np.ceil(1.0 / alpha))
    if n < minimum:
        raise ConformalCalibrationError(
            f"Calibration set too small for alpha={alpha}: need at least "
            f"{minimum} samples (got {n}). The empirical "
            f"(1 - alpha)-quantile is undefined below this size."
        )
    if n < 100:
        import warnings

        warnings.warn(
            f"Split-conformal calibration size {n} is below the recommended "
            "100 sample minimum (Angelopoulos & Bates 2023). The marginal "
            "coverage guarantee will be noisy.",
            UserWarning,
            stacklevel=2,
        )


# ---------------------------------------------------------------------------
# Non-conformity score families
# ---------------------------------------------------------------------------


def _lac_scores_for_labels(probabilities: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    r"""LAC score :math:`s_i = 1 - \\hat p_{y_i}(x_i)`."""
    rows = np.arange(len(probabilities))
    return 1.0 - probabilities[rows, y_true.astype(np.int64)]


def _aps_scores_for_labels(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    r"""APS calibration score for each sample's true label.

    Algorithm (Romano, Sesia & Candes 2020 eq. 1):

        1. Let pi_i be the index permutation that sorts probabilities in
           DECREASING order for sample i.
        2. Let rank_i be the rank of the true label under pi_i.
        3. APS_i = sum_{k=1..rank_i} p_{pi_i(k)} - U_i * p_{y_i}, where
           U_i ~ Uniform(0, 1) is a tie-break draw.

    The Uniform random subtraction is the "randomized" APS that gives an
    exact (rather than conservative) marginal coverage. When the rank is 1
    the score equals U_i * p_{y_i}, so the lowest-probability test samples
    receive higher scores - the inverse of LAC, as desired.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n, k = probabilities.shape
    sorted_idx = np.argsort(-probabilities, axis=1)  # descending
    sorted_p = np.take_along_axis(probabilities, sorted_idx, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)

    # rank of the true label under each row's descending order.
    rows = np.arange(n)
    # position[i, y] gives the rank of class y for sample i.
    inverse_idx = np.argsort(sorted_idx, axis=1)
    rank_of_true = inverse_idx[rows, y_true.astype(np.int64)]

    # cum_p up to (and including) the true-label rank.
    cum_up_to_true = cum_p[rows, rank_of_true]
    p_of_true = probabilities[rows, y_true.astype(np.int64)]
    u = rng.uniform(0.0, 1.0, size=n).astype(np.float64)
    return cum_up_to_true - u * p_of_true


def _aps_scores_for_all_labels(
    probabilities: np.ndarray,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    r"""APS score for every (sample, class) pair (used at prediction time).

    Returns an ``(n_samples, n_classes)`` matrix; a class is included in the
    prediction set when its APS score is at most the calibration quantile.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n, k = probabilities.shape
    sorted_idx = np.argsort(-probabilities, axis=1)
    sorted_p = np.take_along_axis(probabilities, sorted_idx, axis=1)
    cum_p = np.cumsum(sorted_p, axis=1)
    inverse_idx = np.argsort(sorted_idx, axis=1)

    rows = np.arange(n)[:, None]
    cols = np.arange(k)[None, :]
    # For sample i and class c, find the rank of c in sample i's descending
    # order: inverse_idx[i, c].
    rank_of_c = inverse_idx
    cum_up_to_c = cum_p[rows, rank_of_c]
    p_of_c = probabilities  # shape (n, k)
    u = rng.uniform(0.0, 1.0, size=(n, k)).astype(np.float64)
    return cum_up_to_c - u * p_of_c


def _resolve_method(method: ConformalMethod, n_classes: int) -> Literal["lac", "aps"]:
    if method == "lac":
        return "lac"
    if method == "aps":
        return "aps"
    # "auto" - v5 default.
    return "lac" if n_classes == 2 else "aps"


# ---------------------------------------------------------------------------
# Calibration + prediction
# ---------------------------------------------------------------------------


def calibrate_split_conformal(
    *,
    model: Any,
    X_cal: pd.DataFrame,
    y_cal: np.ndarray,
    alpha: float = 0.1,
    method: ConformalMethod = "auto",
    coverage_interpretation: CoverageInterpretation = "marginal",
    aps_seed: int = 20260514,
) -> ConformalCalibration:
    r"""Compute the conformal quantile from a calibration fold.

    Args:
        model: Trained classifier with ``.predict_proba(X)``.
        X_cal: Calibration features.
        y_cal: Calibration integer labels.
        alpha: Target miscoverage in (0, 1). Default 0.1 (90 percent coverage).
        method: ``"lac"`` / ``"aps"`` / ``"auto"`` (default; v5 dispatch:
            LAC for binary, APS for multi-class).
        coverage_interpretation: ``"marginal"`` under exchangeable splits,
            ``"per_cohort_diagnostic"`` under leave-one-cohort-out CV.
        aps_seed: Random seed for the APS tie-break uniforms. Ignored when
            ``method`` resolves to ``"lac"``.

    Returns:
        A :class:`ConformalCalibration` carrying the quantile, the resolved
        method name, and metadata.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    n = len(y_cal)
    _check_min_calibration_size(n, alpha)

    probabilities = np.asarray(model.predict_proba(X_cal), dtype=np.float64)
    n_classes = probabilities.shape[1]
    resolved = _resolve_method(method, n_classes)
    rng = np.random.default_rng(aps_seed)

    if resolved == "lac":
        scores = _lac_scores_for_labels(probabilities, np.asarray(y_cal))
    else:  # aps
        scores = _aps_scores_for_labels(probabilities, np.asarray(y_cal), rng=rng)

    # Romano et al. 2019 finite-sample-corrected quantile level.
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    quantile = float(np.quantile(scores, level, method="higher"))

    labels: tuple[str, ...] = getattr(
        model,
        "_microflow_class_labels",
        tuple(str(c) for c in getattr(model, "classes_", range(n_classes))),
    )
    return ConformalCalibration(
        alpha=alpha,
        quantile=quantile,
        n_calibration=n,
        class_labels=labels,
        method=resolved,
        coverage_interpretation=coverage_interpretation,
    )


def predict_conformal_sets(
    *,
    model: Any,
    calibration: ConformalCalibration,
    X_test: pd.DataFrame,
    sample_ids: list[str] | None = None,
    aps_seed: int = 20260514,
) -> list[ConformalPredictionSet]:
    r"""Build per-sample :class:`ConformalPredictionSet` from a test set.

    For LAC: include class ``k`` iff :math:`1 - \\hat p_k(x) \\le \\hat q`.
    For APS: include class ``k`` iff its APS score is at most :math:`\\hat q`.

    Args:
        model: Trained classifier with ``.predict_proba``.
        calibration: Output of :func:`calibrate_split_conformal`.
        X_test: Test features.
        sample_ids: Optional list of sample identifiers; defaults to the
            DataFrame index.
        aps_seed: Random seed for the APS tie-break uniforms. Ignored for LAC.

    Returns:
        List of :class:`ConformalPredictionSet`, one per row of ``X_test``.
    """
    proba = np.asarray(model.predict_proba(X_test), dtype=np.float64)
    if proba.shape[1] != len(calibration.class_labels):
        raise ValueError(
            "predict_conformal_sets: model output dim "
            f"{proba.shape[1]} does not match calibration class count "
            f"{len(calibration.class_labels)}."
        )
    if sample_ids is None:
        sample_ids = [str(idx) for idx in X_test.index]

    rng = np.random.default_rng(aps_seed)
    if calibration.method == "aps":
        scores = _aps_scores_for_all_labels(proba, rng=rng)
    else:  # lac
        scores = 1.0 - proba

    sets: list[ConformalPredictionSet] = []
    for i, sid in enumerate(sample_ids):
        included = tuple(
            calibration.class_labels[k]
            for k in range(len(calibration.class_labels))
            if scores[i, k] <= calibration.quantile
        )
        sets.append(
            ConformalPredictionSet(
                sample_id=sid,
                class_labels=calibration.class_labels,
                prediction_set=included,
                alpha=calibration.alpha,
                quantile=calibration.quantile,
                coverage_kind=calibration.coverage_interpretation,
            )
        )
    return sets


def empirical_coverage(
    *,
    prediction_sets: list[ConformalPredictionSet],
    y_true: list[str],
    by_class: bool = False,
) -> float | dict[str, float]:
    r"""Empirical fraction of test samples whose true label lies in the predicted set.

    Note: this is the *raw* empirical coverage. Its interpretation depends on
    ``prediction_sets[i].coverage_kind``. If the coverage_kind is
    ``"per_cohort_diagnostic"``, do NOT phrase the returned value as a
    guarantee in any report - it is a diagnostic of cohort-shift severity
    (v5_08 section M4.3, the E1 audit correction).

    Args:
        prediction_sets: List of :class:`ConformalPredictionSet`.
        y_true: True labels in the same order.
        by_class: If True (v5_08 section M4.3 failure-mode 3), return a dict
            ``{class_label -> coverage}`` of per-class empirical coverages.
            This is mandatory reporting under class-imbalanced cohorts (the
            v5 default; see ``downstream/cohort_audit.py``). If False
            (default), return the scalar marginal coverage.

    Returns:
        ``float`` if ``by_class=False``; ``dict[str, float]`` keyed by class
        label otherwise. The dict always reports a value for every class
        seen in ``y_true``, even if zero samples were covered.

    Raises:
        ValueError: Length mismatch between sets and labels.
    """
    if len(prediction_sets) != len(y_true):
        raise ValueError(
            f"empirical_coverage: length mismatch {len(prediction_sets)} vs {len(y_true)}."
        )
    if not prediction_sets:
        return {} if by_class else 0.0
    if not by_class:
        n_covered = sum(
            1 for ps, y in zip(prediction_sets, y_true, strict=True) if y in ps.prediction_set
        )
        return n_covered / len(prediction_sets)

    per_class_total: dict[str, int] = {}
    per_class_covered: dict[str, int] = {}
    for ps, y in zip(prediction_sets, y_true, strict=True):
        per_class_total[y] = per_class_total.get(y, 0) + 1
        if y in ps.prediction_set:
            per_class_covered[y] = per_class_covered.get(y, 0) + 1
    return {
        label: per_class_covered.get(label, 0) / per_class_total[label] for label in per_class_total
    }
