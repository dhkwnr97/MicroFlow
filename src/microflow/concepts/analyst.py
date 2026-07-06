"""LLM-as-Analyst output concepts.

The Analyst layer interprets a quantitative report (predictions, conformal
sets, SHAP attributions) and produces a structured, citation-grounded
narrative. The concepts here are the *contract* between the multi-provider
LLM machinery in :mod:`microflow.analyst` and the report generator in
:mod:`microflow.reporting`.

Three hard invariants apply at this layer (see ``.claude/rules/copyright-analyst.md``
and FINAL_02 section 3):

1. **Quote length cap (15 words).** Every quoted excerpt from PubMed must be
   no more than 15 words. The cap is enforced at the concept boundary via
   :class:`Citation`'s ``quote`` field validator.
2. **One quote per PMID.** A single source contributes at most one quote
   anywhere in an :class:`AnalystOutput`. Enforced at the model_validator
   level so it catches duplicate PMID across nested ``BiomarkerInterpretation``
   instances.
3. **Every claim cited.** Each :class:`BiomarkerInterpretation` must
   reference at least one :class:`Citation` if the field
   ``has_literature_support`` is True. Unsourced claims are tolerated only
   when the Analyst explicitly marks them as ``has_literature_support=False``.

The Analyst additionally surfaces a verbatim conformal-coverage caveat
(see FINAL_AUDIT section E1) at the report level. That caveat lives in
:mod:`microflow.reporting.language` rather than here because it is the
*report's* responsibility, not the Analyst's.

Clinical recommendations are gated. The ``clinical_recommendation`` field
is None by default and can only be populated when the calling code passes
``research_use_only=False``. This is the boundary the entire pipeline uses
to keep itself within research-tool scope.
"""

from __future__ import annotations

import re
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

__all__ = [
    "AnalystOutput",
    "BiomarkerDirection",
    "BiomarkerInterpretation",
    "Citation",
    "ConfidenceCaveat",
]


_CONCEPT_MODEL_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
)


_NON_EMPTY_STR = Annotated[
    str,
    StringConstraints(min_length=1, strip_whitespace=False),
]

# Maximum words per quoted excerpt - this is the copyright-compliance line.
# See FINAL_02 section 3 and ``.claude/rules/copyright-analyst.md``.
_MAX_QUOTE_WORDS: Final[int] = 15


def _word_count(s: str) -> int:
    """Count whitespace-separated words in a quote.

    Uses the regex ``\\s+`` split rather than ``str.split()`` so that exotic
    Unicode whitespace (em space, ideographic space) is treated consistently.
    """
    return len([w for w in re.split(r"\s+", s.strip()) if w])


# ---------------------------------------------------------------------------
# Citation
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """Reference to one PubMed-indexed paper.

    Hard invariants enforced here:

    * ``pmid`` is a positive integer (PubMed identifiers are 1-based).
    * ``quote`` is at most 15 words. The cap is the copyright-compliance
      line - longer quotations risk substantial similarity to the source.
    * Year is in ``[1900, 2100]`` (sanity).
    """

    model_config = _CONCEPT_MODEL_CONFIG

    pmid: int = Field(
        ...,
        gt=0,
        description="PubMed identifier; positive integer.",
    )
    title: _NON_EMPTY_STR = Field(
        ...,
        description="Paper title.",
    )
    year: int = Field(
        ...,
        ge=1900,
        le=2100,
        description="Publication year.",
    )
    authors: tuple[_NON_EMPTY_STR, ...] = Field(
        ...,
        min_length=1,
        description="Author names in publication order. At least one required.",
    )
    journal: _NON_EMPTY_STR | None = Field(
        default=None,
        description="Journal name (optional).",
    )
    quote: _NON_EMPTY_STR | None = Field(
        default=None,
        description=(
            "Verbatim excerpt from the paper, no more than 15 words. The "
            "concept-level cap is the copyright-compliance line; longer "
            "quotations risk substantial similarity to the source. Set to "
            "None if the citation supports a paraphrased claim only."
        ),
    )

    @field_validator("quote", mode="after")
    @classmethod
    def _quote_within_word_cap(cls, v: str | None) -> str | None:
        if v is None:
            return None
        n = _word_count(v)
        if n > _MAX_QUOTE_WORDS:
            raise ValueError(
                f"Citation.quote exceeds {_MAX_QUOTE_WORDS}-word cap: got {n} words. "
                "This is the copyright-compliance limit; paraphrase the source instead."
            )
        return v


# ---------------------------------------------------------------------------
# BiomarkerInterpretation
# ---------------------------------------------------------------------------


BiomarkerDirection = Literal["up_in_case", "down_in_case", "neutral"]
"""Direction of biomarker change in cases (vs controls).

* ``up_in_case``: feature has higher abundance/value in case samples.
* ``down_in_case``: feature has lower abundance/value in case samples.
* ``neutral``: the LLM cannot or will not commit to a direction.
"""


class BiomarkerInterpretation(BaseModel):
    """LLM's interpretation of one biomarker (one ranked feature).

    The downstream classifier (LightGBM/HGT) produces a ranked list of
    features by SHAP magnitude; the Analyst's job is to attach a *narrative*
    to each top feature: which direction it moves in disease, what
    mechanistic hypotheses exist in the literature, and how confident the
    LLM is in that interpretation.

    Each interpretation MUST reference at least one :class:`Citation` if
    ``has_literature_support`` is True - this is the "every claim cited"
    invariant.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    feature_id: _NON_EMPTY_STR = Field(
        ...,
        description="Feature identifier (links to OTU/ASV/MAG in the abundance table).",
    )
    feature_name: _NON_EMPTY_STR = Field(
        ...,
        description="Human-readable feature label (e.g., 'Faecalibacterium prausnitzii').",
    )
    direction: BiomarkerDirection = Field(
        ...,
        description="Direction of change between case and control.",
    )
    narrative: _NON_EMPTY_STR = Field(
        ...,
        description=(
            "1-3 sentence LLM narrative. Every factual claim must be "
            "supported by one of the attached citations."
        ),
    )
    has_literature_support: bool = Field(
        ...,
        description=(
            "True if at least one Citation supports the narrative. "
            "False is permitted but marks the narrative as exploratory."
        ),
    )
    citations: tuple[Citation, ...] = Field(
        default=(),
        description="PubMed citations grounding the narrative.",
    )

    @model_validator(mode="after")
    def _check_citation_required(self) -> Self:
        if self.has_literature_support and len(self.citations) == 0:
            raise ValueError(
                f"BiomarkerInterpretation({self.feature_id!r}) declares "
                "has_literature_support=True but has no citations attached. "
                "Either provide citations or set has_literature_support=False."
            )
        return self


# ---------------------------------------------------------------------------
# ConfidenceCaveat
# ---------------------------------------------------------------------------


class ConfidenceCaveat(BaseModel):
    """One caveat about the confidence of a piece of the Analyst output.

    Used to surface conformal-coverage warnings, cohort-shift warnings, and
    abstention rates honestly in the report.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    category: Literal[
        "conformal_coverage",
        "cohort_shift",
        "abstention",
        "fairness_gap",
        "small_sample",
        "literature_sparse",
        "other",
    ] = Field(..., description="Caveat category.")
    severity: Literal["info", "warn", "critical"] = Field(
        ..., description="How seriously the user should weigh this caveat."
    )
    message: _NON_EMPTY_STR = Field(
        ...,
        description="Human-readable caveat text. Surfaced verbatim in the report.",
    )


# ---------------------------------------------------------------------------
# AnalystOutput
# ---------------------------------------------------------------------------


class AnalystOutput(BaseModel):
    """The full LLM-as-Analyst output for one run.

    Top-level invariants:

    * At most one Citation per PMID across the entire output (counted across
      every nested ``BiomarkerInterpretation``).
    * ``key_findings`` has 3-5 entries (FINAL_02 section 3 spec).
    * ``clinical_recommendation`` is None unless ``research_use_only=False``
      was explicitly set by the caller.

    The verbatim conformal-coverage caveat from FINAL_AUDIT section E1 is
    *not* the Analyst's responsibility - it is appended by the report
    generator. That separation prevents the LLM from accidentally
    paraphrasing the load-bearing caveat language.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    headline: _NON_EMPTY_STR = Field(
        ...,
        description="2-3 sentence headline summary.",
    )
    key_findings: tuple[_NON_EMPTY_STR, ...] = Field(
        ...,
        description="3-5 bullet-point key findings.",
    )
    biomarker_interpretations: tuple[BiomarkerInterpretation, ...] = Field(
        default=(),
        description="Per-biomarker narratives, in ranked order (top feature first).",
    )
    caveats: tuple[ConfidenceCaveat, ...] = Field(
        default=(),
        description="Confidence caveats surfaced in the report.",
    )
    abstention_list: tuple[str, ...] = Field(
        default=(),
        description=(
            "Sample IDs for which the conformal predictor returned an "
            "ambiguous prediction set (set size != 1). Reported transparently."
        ),
    )
    clinical_recommendation: _NON_EMPTY_STR | None = Field(
        default=None,
        description=(
            "Clinical recommendation. ALWAYS None unless the caller explicitly "
            "passed ``research_use_only=False`` to the Analyst runner."
        ),
    )
    research_use_only: bool = Field(
        default=True,
        description=(
            "If True (default), ``clinical_recommendation`` must be None. "
            "Setting False is the documented opt-in for clinical contexts."
        ),
    )
    llm_model_name: _NON_EMPTY_STR = Field(
        ...,
        description="LLM that produced this output (e.g. 'claude-haiku-4-5').",
    )
    prompt_template_version: _NON_EMPTY_STR = Field(
        ...,
        description="Version of the three-step Analyst prompt template used.",
    )

    @field_validator("key_findings", mode="after")
    @classmethod
    def _three_to_five_findings(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if not (3 <= len(v) <= 5):
            raise ValueError(
                f"AnalystOutput.key_findings must contain 3-5 entries (FINAL_02 §3), got {len(v)}."
            )
        return v

    @model_validator(mode="after")
    def _enforce_unique_pmids_and_gating(self) -> Self:
        # Collect every PMID referenced anywhere in the output.
        pmid_seen: dict[int, str] = {}
        for bi in self.biomarker_interpretations:
            for cite in bi.citations:
                if cite.pmid in pmid_seen:
                    raise ValueError(
                        f"AnalystOutput: PMID {cite.pmid} is cited more than once "
                        "(once-per-source rule, FINAL_02 §3). First seen in "
                        f"biomarker {pmid_seen[cite.pmid]!r}, again in {bi.feature_id!r}."
                    )
                pmid_seen[cite.pmid] = bi.feature_id

        # Research-only gating.
        if self.research_use_only and self.clinical_recommendation is not None:
            raise ValueError(
                "AnalystOutput: clinical_recommendation must be None when "
                "research_use_only=True. To populate it, the calling code must "
                "set research_use_only=False explicitly."
            )
        return self

    @property
    def n_biomarkers(self) -> int:
        return len(self.biomarker_interpretations)

    @property
    def all_pmids(self) -> tuple[int, ...]:
        """Every PMID referenced anywhere in the output, deduplicated, sorted."""
        seen: set[int] = set()
        for bi in self.biomarker_interpretations:
            for cite in bi.citations:
                seen.add(cite.pmid)
        return tuple(sorted(seen))
