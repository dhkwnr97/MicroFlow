r"""Gather typed concepts into a single :class:`ReportData`.

Inputs: predictions, conformal sets, SHAP attributions, QC verdicts,
Analyst output. Output: one frozen dataclass that the HTML / PDF
renderers consume.

Construction is intentionally explicit (no implicit defaults) so a
report cannot ship without each major section.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

# ====================== TYPE CHECKING IMPORTS ======================
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from microflow.concepts.analyst import AnalystOutput
    from microflow.concepts.prediction import (
        ConformalPredictionSet,
        Prediction,
        SHAPExplanation,
    )
    from microflow.concepts.provenance import QCStatus
# ===================================================================

__all__ = ["ReportData", "assemble_report_data"]


@dataclass(frozen=True)
class ReportData:
    r"""All data the report renderer needs in one object.

    Attributes:
        title: Report title (e.g., ``"MicroFlow IBD analysis report"``).
        generated_at: ISO-8601 UTC timestamp.
        predictions: Per-sample classifier predictions.
        conformal_sets: Per-sample conformal prediction sets (same order
            as ``predictions``).
        shap_explanations: SHAP attribution for each top sample (typically
            the same order as ``predictions``).
        qc_verdicts: Pipeline QC verdicts.
        analyst_output: Final :class:`AnalystOutput` (or None if the
            Analyst was disabled).
        per_cohort_coverage: Optional dict mapping cohort id ->
            empirical coverage (diagnostic, not guarantee).
        target_alpha: Target miscoverage used to fit the conformal predictor.
    """

    title: str
    generated_at: str
    predictions: tuple[Prediction, ...]
    conformal_sets: tuple[ConformalPredictionSet, ...]
    shap_explanations: tuple[SHAPExplanation, ...]
    qc_verdicts: tuple[QCStatus, ...]
    analyst_output: AnalystOutput | None
    per_cohort_coverage: dict[str, float] | None
    target_alpha: float


def assemble_report_data(
    *,
    title: str,
    predictions: Sequence[Prediction],
    conformal_sets: Sequence[ConformalPredictionSet],
    shap_explanations: Sequence[SHAPExplanation],
    qc_verdicts: Sequence[QCStatus],
    analyst_output: AnalystOutput | None,
    target_alpha: float,
    per_cohort_coverage: dict[str, float] | None = None,
) -> ReportData:
    r"""Construct a frozen :class:`ReportData`.

    Light cross-validation:
        * ``conformal_sets`` and ``predictions`` must have the same length.
        * Sample ids must line up element-wise (caller's responsibility
          beyond this).
    """
    if len(conformal_sets) != len(predictions):
        raise ValueError(
            "assemble_report_data: conformal_sets and predictions must have the same length."
        )
    if not (0.0 < target_alpha < 1.0):
        raise ValueError(f"target_alpha must be in (0, 1), got {target_alpha}.")
    return ReportData(
        title=title,
        generated_at=datetime.now(tz=UTC).isoformat(),
        predictions=tuple(predictions),
        conformal_sets=tuple(conformal_sets),
        shap_explanations=tuple(shap_explanations),
        qc_verdicts=tuple(qc_verdicts),
        analyst_output=analyst_output,
        per_cohort_coverage=dict(per_cohort_coverage) if per_cohort_coverage else None,
        target_alpha=target_alpha,
    )
