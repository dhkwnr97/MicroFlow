"""Verbatim caveat text used by the report.

These strings are *load-bearing*: they encode the correct interpretation
of MicroFlow's conformal-prediction outputs as established in
FINAL_AUDIT section E1 (the cohort-shift correction). Any paraphrase
risks weakening the guarantee, so the strings are constants that are
included in every report verbatim.

Tests in :file:`tests/reporting/test_snapshot.py` assert that
:data:`CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT` appears verbatim in the
rendered PDF, so accidental edits break CI before they reach a user.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT",
    "CONFORMAL_COVERAGE_MARGINAL_DESCRIPTION",
    "PER_CLASS_COVERAGE_ADDENDUM",
    "RESEARCH_USE_ONLY_NOTICE",
]


CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT: Final[str] = (
    "Per-cohort empirical coverage is reported as a diagnostic of cohort-shift "
    "severity, not a coverage guarantee. The split-conformal marginal coverage "
    "guarantee P(y in C(x)) >= 1 - alpha holds only under exchangeability "
    "between calibration and test data. Under leave-one-cohort-out cross-validation "
    "the held-out cohort is out-of-distribution relative to the calibration set, "
    "so empirical coverage on that cohort indicates how severe the cohort shift "
    "is rather than guaranteeing any specific level. True cohort-conditional "
    "coverage under covariate shift requires weighted-conformal extensions "
    "(Tibshirani et al. 2019) and is out-of-scope for MicroFlow."
)
"""Verbatim caveat block from FINAL_AUDIT section E1. Do NOT paraphrase."""


CONFORMAL_COVERAGE_MARGINAL_DESCRIPTION: Final[str] = (
    "Split-conformal prediction sets carry a marginal coverage guarantee: "
    "P(y in C(x)) >= 1 - alpha under exchangeability between calibration and "
    "test data. The prediction set may be a singleton (confident), a non-singleton "
    "subset (ambiguous / abstain), or rarely empty (the calibration threshold "
    "excluded every class)."
)


PER_CLASS_COVERAGE_ADDENDUM: Final[str] = (
    "Per-class empirical coverages (cases and controls) are reported separately "
    "below the marginal coverage figure. Under class imbalance (which is the norm "
    "for the headline IBD cohorts: GMrepo v3 67 percent positive, Compendium 33 "
    "percent positive, HMP2 IBDMDB baseline 69 percent positive), reporting only "
    "the marginal coverage can hide a systematic miscoverage of the minority "
    "class. A pass on the marginal figure with a markedly worse minority-class "
    "figure indicates that the conformal threshold is being met by a "
    "majority-class-favoring decision boundary; consult the cohort-prevalence "
    "audit section before acting on the prediction sets."
)
"""Verbatim per-class coverage addendum (v5_08 section M4.3 failure-mode 3). Do NOT paraphrase."""


RESEARCH_USE_ONLY_NOTICE: Final[str] = (
    "MicroFlow is a research tool. The narratives and biomarker interpretations "
    "in this report are produced by a large language model from quantitative "
    "outputs and are intended for hypothesis generation, not clinical "
    "decision-making. No clinical recommendations are included unless the run "
    "was explicitly configured with research_use_only=False; see the MicroFlow "
    "documentation for the conditions under which that override is appropriate."
)
