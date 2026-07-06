r"""Cohort-prevalence audit (v5 new invariant, ``v5_04`` section 4.6).

Cohort-level class imbalance is the most common silent failure mode in
microbiome biomarker studies. Concrete example from v5_04:

    GMrepo v3:     ~67 percent IBD positive
    Compendium:    ~33 percent IBD positive
    HMP2 IBDMDB:   ~69 percent IBD positive

If we train a downstream classifier on the pooled cohort without
acknowledging this skew, the model learns to use **cohort identity** as a
proxy for disease label. Conformal coverage on the training cohorts looks
fine; per-cohort coverage on a *held-out* cohort collapses because the
proxy no longer exists. The signal is real (the cohort is enriched), the
prediction is real, but the biology being modeled is not.

This module exposes a single primitive:

    :func:`audit_cohort_prevalence` -> :class:`microflow.concepts.QCStatus`

which returns a typed verdict the report-generation layer surfaces.
Threshold: if the maximum positive-rate **ratio** across cohort pairs is
greater than 2.0, the verdict is ``"warn"`` (v5_04 line 94) and the
report should enable a fixed-effect cohort term in the downstream model
by default. The threshold is exposed as a module constant so callers and
tests share a single source of truth.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Final

import pandas as pd

from microflow.concepts.provenance import QCStatus

__all__ = [
    "COHORT_PREVALENCE_RATIO_THRESHOLD",
    "CohortPrevalenceTable",
    "audit_cohort_prevalence",
    "build_cohort_prevalence_table",
]


COHORT_PREVALENCE_RATIO_THRESHOLD: Final[float] = 2.0
r"""Maximum allowed positive-rate ratio across cohort pairs (v5_04 line 94).

If ``max(p_i) / min(p_j) > 2.0`` for cohorts i, j, the audit raises a
``"warn"`` QCStatus and the downstream classifier defaults to including
a fixed-effect cohort term."""


# Pandas DataFrame is awkward to type at the alias level (mypy would need
# a TypedDict for the columns); we document the schema in the helper's
# docstring instead.
CohortPrevalenceTable = pd.DataFrame
r"""A DataFrame with columns:

    cohort: str                  (the cohort identifier)
    n_samples: int               (number of samples in this cohort)
    n_positive: int              (number whose target label == positive_label)
    positive_rate: float         (n_positive / n_samples in [0, 1])

Sorted by cohort name for determinism. One row per cohort."""


def build_cohort_prevalence_table(
    *,
    cohort_labels: pd.Series,
    y_true: pd.Series,
    positive_label: str,
) -> CohortPrevalenceTable:
    r"""Compute the per-cohort positive-rate table.

    Args:
        cohort_labels: Per-sample cohort identifier (string). Aligned with
            ``y_true`` by index.
        y_true: Per-sample target label.
        positive_label: The label value that counts as "positive" for
            prevalence-rate computation (e.g. ``"IBD"`` in an IBD cohort).

    Returns:
        :data:`CohortPrevalenceTable`.

    Raises:
        ValueError: ``cohort_labels`` and ``y_true`` have mismatched indices.
    """
    if not cohort_labels.index.equals(y_true.index):
        raise ValueError(
            "build_cohort_prevalence_table: cohort_labels and y_true must share the same index."
        )
    df = pd.DataFrame(
        {"cohort": cohort_labels.astype(str).values, "label": y_true.astype(str).values}
    )
    grouped = df.groupby("cohort")
    rows: list[dict[str, object]] = []
    for cohort, sub in grouped:
        n_samples = len(sub)
        n_positive = int((sub["label"] == positive_label).sum())
        positive_rate = n_positive / n_samples if n_samples > 0 else 0.0
        rows.append(
            {
                "cohort": str(cohort),
                "n_samples": n_samples,
                "n_positive": n_positive,
                "positive_rate": float(positive_rate),
            }
        )
    return pd.DataFrame(rows).sort_values("cohort").reset_index(drop=True)


def audit_cohort_prevalence(
    table: CohortPrevalenceTable,
    *,
    threshold: float = COHORT_PREVALENCE_RATIO_THRESHOLD,
    step_name: str = "cohort_prevalence_audit",
) -> QCStatus:
    r"""Run the prevalence-ratio check and return a typed verdict.

    The verdict is:

    * ``"pass"`` -- single cohort, or max-to-min positive-rate ratio
      :math:`\\le` threshold.
    * ``"warn"`` -- ratio > threshold (the v5 default of 2.0 fires). The
      downstream classifier should include a fixed-effect cohort term and
      the report should surface the prevalence table with a banner.
    * ``"fail"`` -- not used here; cohort imbalance is reportable, not
      blocking.

    Args:
        table: Output of :func:`build_cohort_prevalence_table`.
        threshold: Ratio threshold (default 2.0 per ``v5_04`` line 94).
        step_name: Step label that appears on the resulting QCStatus.

    Returns:
        :class:`microflow.concepts.QCStatus`.
    """
    if len(table) == 0:
        # No cohorts to compare -- treat as a pass with a flag in metrics.
        return QCStatus(
            step=step_name,
            status="pass",
            metrics={"n_cohorts": 0.0, "max_ratio": 1.0},
            message="No cohorts supplied to cohort-prevalence audit.",
            timestamp=datetime.now(tz=UTC),
        )

    positive_rates = table["positive_rate"].to_numpy()
    n_cohorts = len(table)
    # Guard against a zero rate which would explode the ratio. Treat zero
    # rates as a near-zero floor for the ratio computation but report the
    # actual value in the prevalence table.
    floor = 1e-6
    safe_rates = positive_rates.clip(min=floor)
    max_ratio = float(safe_rates.max() / safe_rates.min())

    if n_cohorts <= 1:
        status: str = "pass"
        message = (
            f"Single cohort ({table.iloc[0]['cohort']}); no inter-cohort prevalence ratio to audit."
        )
    elif max_ratio > threshold:
        status = "warn"
        message = (
            f"Cohort positive-rate ratio {max_ratio:.2f} exceeds the v5 "
            f"threshold {threshold:.2f}. Enable a fixed-effect cohort term "
            "in the downstream model and surface the prevalence table in "
            "the report. See `v5_04` section 4.6."
        )
    else:
        status = "pass"
        message = (
            f"Cohort positive-rate ratio {max_ratio:.2f} is within the v5 "
            f"threshold {threshold:.2f}."
        )

    return QCStatus(
        step=step_name,
        status=status,  # type: ignore[arg-type]
        metrics={
            "n_cohorts": float(n_cohorts),
            "max_ratio": max_ratio,
            "min_positive_rate": float(positive_rates.min()),
            "max_positive_rate": float(positive_rates.max()),
        },
        message=message,
        timestamp=datetime.now(tz=UTC),
    )
