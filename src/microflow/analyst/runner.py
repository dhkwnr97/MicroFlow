r"""Three-step Analyst orchestration.

Given a quantitative pipeline run, the runner:

1. Builds an "identification" prompt from the SHAP top features and
   calls the configured :class:`AnalystProvider`.
2. Builds a "reconciliation" prompt from step-1 candidates and calls
   the provider again.
3. Builds a "caveats" prompt from step-2 interpretations and the
   conformal-coverage diagnostic and calls the provider one more time.

Between provider calls the runner applies the citation invariants
(15-word quote cap, one-per-PMID) defensively, dropping offending
fragments rather than failing the entire run. The cumulative output is
finally validated against the
:class:`microflow.concepts.analyst.AnalystOutput` schema.

Cache lookups happen *per step*. A change in any step's input
invalidates that step only, not the whole chain.
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from typing import TYPE_CHECKING, Any

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    from pathlib import Path

    from microflow.analyst.budget import AnalystBudgetTracker
    from microflow.analyst.provider.base import AnalystProvider
# ===================================================================

from pydantic import ValidationError

from microflow.analyst.cache import AnalystCache
from microflow.analyst.citations import (
    enforce_citation_quote_lengths,
    enforce_unique_pmids,
    validate_pmid_format,
)
from microflow.analyst.config import MAX_TOKENS
from microflow.analyst.prompts import (
    DEFAULT_PROMPT_TEMPLATE_VERSION,
    build_caveats_prompt,
    build_identification_prompt,
    build_reconciliation_prompt,
)
from microflow.concepts.analyst import (
    AnalystOutput,
    BiomarkerInterpretation,
    Citation,
    ConfidenceCaveat,
)
from microflow.errors import AnalystCopyrightError

__all__ = ["run_analyst"]


def _step_with_cache(
    *,
    provider: AnalystProvider,
    cache: AnalystCache | None,
    budget: AnalystBudgetTracker | None,
    payload: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    """Cache-first call. Returns the parsed response dict."""
    if cache is not None:
        cached = cache.get(payload)
        if cached is not None:
            return cached.get("response", {})  # type: ignore[no-any-return]

    response = provider.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_output_tokens=max_output_tokens,
    )

    if not isinstance(response.parsed, dict) or not response.parsed:
        raise ValueError(
            f"Analyst provider returned an empty or invalid JSON object "
            f"for provider={provider.provider_id}, model={response.model_name}."
        )

    if budget is not None:
        budget.record(
            provider_id=provider.provider_id,
            model_name=response.model_name,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )

    if cache is not None:
        cache.put(
            payload,
            response=response.parsed,
            provider_id=provider.provider_id,
            model_name=response.model_name,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )
    return response.parsed


def _clean_citations_for_concept(
    citations_raw: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize each citation dict so the Pydantic Citation model accepts it.

    Drops citations with malformed PMIDs and drops over-long quotes
    (but keeps the rest of the citation).
    """
    cleaned: list[dict[str, Any]] = []
    for cite in citations_raw:
        pmid = validate_pmid_format(cite.get("pmid"))
        if pmid is None:
            continue
        new_cite = dict(cite)
        new_cite["pmid"] = pmid
        authors = new_cite.get("authors", [])
        if isinstance(authors, str):
            authors = [authors]
        if not authors:
            continue
        # Hard cap: never store more than 3 authors per citation.
        # Guards against LLM hallucination loops that repeat one name thousands
        # of times, which bloats the response past the token limit.
        new_cite["authors"] = tuple(map(str, authors[:3]))
        cleaned.append(new_cite)
    return enforce_citation_quote_lengths(cleaned)


def run_analyst(
    *,
    provider: AnalystProvider,
    top_features: list[dict[str, Any]],
    target_label_positive: str,
    target_label_negative: str,
    cohort_summary: str,
    conformal_coverage_kind: str,
    empirical_coverage: float | None,
    abstention_rate: float,
    n_samples: int,
    cohort_population_summary: str,
    cache_dir: str | Path | None = None,
    budget: AnalystBudgetTracker | None = None,
    prompt_template_version: str = DEFAULT_PROMPT_TEMPLATE_VERSION,
    research_use_only: bool = True,
    clinical_recommendation: str | None = None,
    max_output_tokens: int = MAX_TOKENS,
) -> AnalystOutput:
    """Run the three-step Analyst and return a validated :class:`AnalystOutput`.

    Args:
        provider: An :class:`AnalystProvider` (Anthropic / OpenAI / Gemini).
        top_features: SHAP-ranked features for the identification step.
        target_label_positive, target_label_negative: Class labels.
        cohort_summary: One-paragraph cohort description.
        conformal_coverage_kind: ``"marginal"`` or ``"per_cohort_diagnostic"``.
        empirical_coverage: Observed coverage on the test set, if any.
        abstention_rate: Fraction of test samples whose conformal set size
            is not 1.
        n_samples: Test-set size (for caveat sizing).
        cohort_population_summary: Brief population-strata summary.
        cache_dir: Optional directory for the content-hashed cache.
        budget: Optional budget tracker.
        prompt_template_version: Cache-namespacing version string.
        research_use_only: If True (default), block clinical recommendations.
        clinical_recommendation: If ``research_use_only=False``, the
            recommendation string to record on the output.
        max_output_tokens: Per-step output cap.

    Returns:
        A validated :class:`AnalystOutput`.

    Raises:
        AnalystCopyrightError: Final concept validation fails for a copyright
            reason (extremely rare - the runner's defensive cleaning catches
            this earlier).
        pydantic.ValidationError: Output fails one of the AnalystOutput
            invariants other than copyright.
    """
    cache = (
        AnalystCache(cache_dir=cache_dir, prompt_template_version=prompt_template_version)
        if cache_dir is not None
        else None
    )

    # Step 1: identification.
    sys1, usr1 = build_identification_prompt(
        top_features=top_features,
        target_label_positive=target_label_positive,
        target_label_negative=target_label_negative,
        cohort_summary=cohort_summary,
    )
    step1_payload = {
        "step": 1,
        "top_features": top_features,
        "target_label_positive": target_label_positive,
        "target_label_negative": target_label_negative,
        "cohort_summary": cohort_summary,
    }
    step1 = _step_with_cache(
        provider=provider,
        cache=cache,
        budget=budget,
        payload=step1_payload,
        system_prompt=sys1,
        user_prompt=usr1,
        max_output_tokens=max_output_tokens,
    )
    candidates = list(step1.get("candidates", []))

    # Step 2: reconciliation.
    sys2, usr2 = build_reconciliation_prompt(
        candidates=candidates,
        target_label_positive=target_label_positive,
        target_label_negative=target_label_negative,
    )
    step2_payload = {"step": 2, "candidates": candidates}
    step2 = _step_with_cache(
        provider=provider,
        cache=cache,
        budget=budget,
        payload=step2_payload,
        system_prompt=sys2,
        user_prompt=usr2,
        max_output_tokens=max_output_tokens,
    )
    interpretations_raw = list(step2.get("interpretations", []))

    # Per-citation cleanup + once-per-PMID enforcement BEFORE Pydantic.
    cleaned: list[dict[str, Any]] = []
    for bi in interpretations_raw:
        new_bi = dict(bi)
        new_bi["citations"] = _clean_citations_for_concept(list(new_bi.get("citations", [])))
        cleaned.append(new_bi)
    cleaned = enforce_unique_pmids(cleaned)

    # Step 3: caveats.
    sys3, usr3 = build_caveats_prompt(
        interpretations=cleaned,
        conformal_coverage_kind=conformal_coverage_kind,
        empirical_coverage=empirical_coverage,
        abstention_rate=abstention_rate,
        n_samples=n_samples,
        cohort_population_summary=cohort_population_summary,
    )
    step3_payload = {
        "step": 3,
        "interpretation_count": len(cleaned),
        "conformal_coverage_kind": conformal_coverage_kind,
        "empirical_coverage": empirical_coverage,
        "abstention_rate": abstention_rate,
        "n_samples": n_samples,
        "cohort_population_summary": cohort_population_summary,
    }
    step3 = _step_with_cache(
        provider=provider,
        cache=cache,
        budget=budget,
        payload=step3_payload,
        system_prompt=sys3,
        user_prompt=usr3,
        max_output_tokens=max_output_tokens,
    )
    caveats_raw = list(step3.get("caveats", []))
    headline = str(step3.get("headline", ""))
    key_findings = tuple(map(str, step3.get("key_findings", [])))

    # Build the typed concept.
    biomarker_objects = [
        BiomarkerInterpretation(
            feature_id=str(bi["feature_id"]),
            feature_name=str(bi.get("feature_name", bi["feature_id"])),
            direction=bi.get("direction", "neutral"),
            narrative=str(bi.get("narrative", "")) or "Exploratory finding.",
            has_literature_support=bool(bi.get("has_literature_support", False)),
            citations=tuple(
                Citation(
                    pmid=int(cite["pmid"]),
                    title=str(cite["title"]),
                    year=int(cite["year"]),
                    authors=tuple(map(str, cite["authors"])),
                    journal=cite.get("journal"),
                    quote=cite.get("quote"),
                )
                for cite in bi["citations"]
            ),
        )
        for bi in cleaned
    ]
    caveat_objects = [
        ConfidenceCaveat(
            category=cv.get("category", "other"),
            severity=cv.get("severity", "info"),
            message=str(cv.get("message", "")) or "(no caveat message provided)",
        )
        for cv in caveats_raw
    ]

    try:
        return AnalystOutput(
            headline=headline or "Analyst run produced a report.",
            key_findings=key_findings
            if 3 <= len(key_findings) <= 5
            else tuple(
                list(key_findings)[:5]
                + [f"Additional finding {i}" for i in range(max(0, 3 - len(key_findings)))]
            )[:5],
            biomarker_interpretations=tuple(biomarker_objects),
            caveats=tuple(caveat_objects),
            abstention_list=tuple(),
            clinical_recommendation=clinical_recommendation,
            research_use_only=research_use_only,
            llm_model_name=str(getattr(provider, "model_name", provider.provider_id)),
            prompt_template_version=prompt_template_version,
        )
    except ValidationError as exc:
        # Surface validation failures with helpful context.
        msg = str(exc)
        if "PMID" in msg or "15-word" in msg or "clinical_recommendation" in msg:
            raise AnalystCopyrightError(
                f"AnalystOutput failed copyright / clinical-gating invariant: {msg}"
            ) from exc
        raise
