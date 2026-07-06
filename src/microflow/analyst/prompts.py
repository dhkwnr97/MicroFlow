r"""Three-step prompt template for the LLM-as-Analyst.

Per FINAL_02 section 3, the Analyst runs three discrete LLM calls in
sequence:

1. **Identification** - take a list of top SHAP-ranked features and
   identify candidate biomarkers (names, directions of change).
2. **Reconciliation** - given the candidates, reconcile each with the
   published literature; produce PubMed citations grounded by PMID.
3. **Caveats** - synthesize confidence caveats based on the conformal
   coverage diagnostic, abstention rate, cohort makeup, and the
   literature density.

The prompts here are *templates* with placeholders for runtime data.
The runner fills them and submits to the configured provider. Versioning
the templates explicitly (``DEFAULT_PROMPT_TEMPLATE_VERSION``) lets the
content-hashed cache key invalidate when a template changes.
"""

from __future__ import annotations

import json
from typing import Any, Final

__all__ = [
    "DEFAULT_PROMPT_TEMPLATE_VERSION",
    "build_caveats_prompt",
    "build_identification_prompt",
    "build_reconciliation_prompt",
]


DEFAULT_PROMPT_TEMPLATE_VERSION: Final[str] = "analyst-v0.2"
"""Bump this when any of the templates below change in a way that would
produce different LLM output for the same input. Cache keys include this
string so a template change invalidates the cache automatically.
"""


_SYSTEM_BASE = (
    "You are MicroFlow's Analyst layer. You interpret quantitative outputs "
    "from a microbiome ML pipeline into research-grade narratives. "
    "Rules you must follow exactly:\n"
    "1. Return only one valid JSON object.\n"
    "2. Do not wrap the JSON in markdown fences.\n"
    "3. Do not write ```json or ``` anywhere in the response.\n"
    "4. The first non-whitespace character must be { and the last non-whitespace character must be }.\n"
    "5. Every factual claim from the published literature must cite a real PubMed PMID.\n"
    "6. Any verbatim quote from a paper is at most 15 words.\n"
    "7. Cite each PMID at most once across the entire response.\n"
    "8. Do NOT provide clinical recommendations - this is a research tool.\n"
    "9. If you are uncertain, say so explicitly rather than confabulating."
)


# ---------------------------------------------------------------------------
# Step 1: Identification
# ---------------------------------------------------------------------------


def build_identification_prompt(
    *,
    top_features: list[dict[str, Any]],
    target_label_positive: str,
    target_label_negative: str,
    cohort_summary: str,
) -> tuple[str, str]:
    """Build the system + user prompt for the Identification step.

    Args:
        top_features: List of dicts with keys ``feature_id``, ``feature_name``,
            ``shap_value``, ``shap_abs_rank``. Pre-sorted by absolute SHAP.
        target_label_positive: Label of the positive class (e.g. ``"IBD"``).
        target_label_negative: Label of the negative class (e.g. ``"healthy"``).
        cohort_summary: 1-3 sentence description of the cohort.

    Returns:
        ``(system_prompt, user_prompt)``.
    """
    system = (
        _SYSTEM_BASE + "\n\nStep 1 of 3: IDENTIFY candidate biomarkers from the SHAP-ranked "
        f"features. Report 3-5 candidates, prioritizing the highest absolute SHAP ranks. "
        f"it is elevated in {target_label_positive!r} (up_in_case), elevated in "
        f"{target_label_negative!r} (down_in_case), or unclear (neutral)."
    )
    payload = {
        "cohort_summary": cohort_summary,
        "target_label_positive": target_label_positive,
        "target_label_negative": target_label_negative,
        "top_features": top_features,
        "response_schema_hint": {
            "candidates": [
                {
                    "feature_id": "<from top_features>",
                    "feature_name": "<human-readable>",
                    "direction": "<one of: up_in_case | down_in_case | neutral>",
                    "rationale": "<one sentence explaining the SHAP signal>",
                }
            ]
        },
    }
    user = json.dumps(payload, indent=2)
    return system, user


# ---------------------------------------------------------------------------
# Step 2: Reconciliation
# ---------------------------------------------------------------------------


def build_reconciliation_prompt(
    *,
    candidates: list[dict[str, Any]],
    target_label_positive: str,
    target_label_negative: str,
) -> tuple[str, str]:
    """Build prompts for the Reconciliation step.

    Args:
        candidates: Output of step 1 - list of ``{feature_id,
            feature_name, direction, rationale}``.
        target_label_positive: Positive class label.
        target_label_negative: Negative class label.

    Returns:
        ``(system_prompt, user_prompt)``.
    """
    system = (
        _SYSTEM_BASE + "\n\nStep 2 of 3: RECONCILE each candidate with published literature. "
        "For each candidate, produce a 1-3 sentence narrative grounded in "
        "PubMed-indexed papers. Cite each claim with a PMID. Any quoted excerpt "
        "is at most 15 words. Cite each PMID at most once across this response. "
        "IMPORTANT: for each citation, list AT MOST 3 authors (first author + up to 2 others). "
        "Do NOT repeat any author name. Keep each citation compact."
    )
    payload = {
        "candidates": candidates,
        "target_label_positive": target_label_positive,
        "target_label_negative": target_label_negative,
        "response_schema_hint": {
            "interpretations": [
                {
                    "feature_id": "<from candidates>",
                    "feature_name": "<from candidates>",
                    "direction": "<from candidates>",
                    "narrative": "<1-3 sentence grounded narrative>",
                    "has_literature_support": True,
                    "citations": [
                        {
                            "pmid": 12345678,
                            "title": "...",
                            "year": 2021,
                            "authors": ["FirstAuthor A", "SecondAuthor B"],
                            "journal": "...",
                            "quote": "<= 15 words OR null",
                        }
                    ],
                }
            ]
        },
    }
    user = json.dumps(payload, indent=2)
    return system, user


# ---------------------------------------------------------------------------
# Step 3: Caveats
# ---------------------------------------------------------------------------


def build_caveats_prompt(
    *,
    interpretations: list[dict[str, Any]],
    conformal_coverage_kind: str,
    empirical_coverage: float | None,
    abstention_rate: float,
    n_samples: int,
    cohort_population_summary: str,
) -> tuple[str, str]:
    """Build prompts for the Caveats step.

    The caveats *must* honor the conformal-coverage interpretation. If
    ``conformal_coverage_kind`` is ``"per_cohort_diagnostic"``, the
    Analyst's caveat must describe the empirical coverage as a diagnostic
    of cohort-shift severity, NEVER as a guarantee. The verbatim caveat
    block from FINAL_AUDIT section E1 lives in
    :mod:`microflow.reporting.language`; the Analyst is asked here only
    to produce additional context, not to re-state the load-bearing
    sentence (which would risk paraphrasing it incorrectly).
    """
    system = (
        _SYSTEM_BASE + "\n\nStep 3 of 3: produce CAVEATS that contextualize the report. "
        "DO NOT restate the verbatim conformal-coverage caveat block - the "
        "report generator inserts that separately. Instead, focus on cohort "
        "size limits, abstention prevalence, fairness gaps if known, and "
        "literature sparsity. Each caveat must have category, severity, and a "
        "1-sentence message. The cohort-shift caveat must use 'diagnostic' "
        "language and never claim coverage as a guarantee."
    )
    payload = {
        "interpretations_summary_count": len(interpretations),
        "conformal_coverage_kind": conformal_coverage_kind,
        "empirical_coverage_observed": empirical_coverage,
        "abstention_rate": abstention_rate,
        "n_samples": n_samples,
        "cohort_population_summary": cohort_population_summary,
        "response_schema_hint": {
            "caveats": [
                {
                    "category": "<one of: conformal_coverage|cohort_shift|abstention|fairness_gap|small_sample|literature_sparse|other>",
                    "severity": "<info|warn|critical>",
                    "message": "<one-sentence caveat>",
                }
            ],
            "headline": "<2-3 sentence overall report headline>",
            "key_findings": ["<3 to 5 bullet-point key findings>"],
            "abstention_list_summary": "<one-sentence summary of which samples abstained>",
        },
    }
    user = json.dumps(payload, indent=2)
    return system, user
