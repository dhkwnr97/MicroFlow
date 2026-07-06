r"""Sample-metadata concepts: cohort, batch variable, conditioning context.

These three carry the *non-abundance* information about a study:

* :class:`Cohort` - the population-level grouping a sample belongs to. Source
  study, country, modality, sample size, optional disease focus.
* :class:`BatchVar` - a single categorical batch variable used by DEBIAS-M
  for batch-effect correction. Holds the per-sample assignment.
* :class:`ConditioningContext` - the four-field conditioning label
  ``(disease, cohort, modality, population)`` passed to the Riemannian
  Conditional Flow Matching network at training and sampling time. Per
  FINAL_04 section 2.3 these are each embedded to 16-dim and concatenated
  into a 64-dim conditioning vector; the dropout probability for
  classifier-free guidance is 0.1.
"""

from __future__ import annotations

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
    "BatchVar",
    "Cohort",
    "ConditioningContext",
    "Modality",
    "PopulationStratum",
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


# ---------------------------------------------------------------------------
# Closed-vocabulary types used throughout the pipeline
# ---------------------------------------------------------------------------


Modality = Literal[
    "16s_v4",  # 16S rRNA amplicon, V4 region (most common)
    "16s_v3v4",  # V3-V4 region
    "16s_v1v2",  # V1-V2 region
    "shotgun_dna",  # shotgun metagenomics
    "long_read",  # PacBio / Nanopore long-read metagenomics
    "metatranscriptomic",
    "metabolomic",
]
"""Sequencing / omics modality. Drives which encoder branch is used in the
split-encoder architecture (per FINAL_03 section 1)."""


PopulationStratum = Literal[
    "european",
    "east_asian",
    "south_asian",
    "african",
    "american_admixed",
    "oceanian",
    "unknown",
]
"""Population strata used for the fairness audit (case C in FINAL_02 section 5).
Granular ancestry is not always available - ``unknown`` is the honest default."""


# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------


class Cohort(BaseModel):
    r"""Population-level grouping for a set of samples.

    A "cohort" in MicroFlow is the unit of leave-one-cohort-out cross-
    validation - all samples sharing the same study and processing
    pipeline form one cohort. This is *not* the same as a "study" (which
    might span multiple processing pipelines) and *not* the same as a
    "batch" (which lives within a cohort).
    """

    model_config = _CONCEPT_MODEL_CONFIG

    cohort_id: _NON_EMPTY_STR = Field(
        ...,
        description="Cohort identifier; usually 'STUDYNAME_VERSION'.",
    )
    study_name: _NON_EMPTY_STR | None = Field(
        default=None,
        description="Source-study name (e.g., 'HMP2', 'GMrepo:PRJEB12345').",
    )
    n_samples: int = Field(
        ...,
        gt=0,
        description="Number of samples in this cohort (must be positive).",
    )
    country: _NON_EMPTY_STR | None = Field(
        default=None,
        description="ISO 3166-1 alpha-3 country code or human-readable country name.",
    )
    modality: Modality = Field(
        ...,
        description="Sequencing / omics modality of this cohort.",
    )
    population: PopulationStratum = Field(
        default="unknown",
        description="Population stratum (used for fairness audit).",
    )
    disease_focus: _NON_EMPTY_STR | None = Field(
        default=None,
        description=(
            "If the cohort was assembled around a specific disease "
            "(e.g., 'IBD', 'CRC'), record it here. None for general-population cohorts."
        ),
    )


# ---------------------------------------------------------------------------
# BatchVar
# ---------------------------------------------------------------------------


class BatchVar(BaseModel):
    r"""A single categorical batch variable.

    DEBIAS-M (Briscoe & Newman 2023) corrects for batch effects by including
    one or more categorical batch variables as fixed effects in a hierarchical
    model. Each ``BatchVar`` instance describes one such variable plus the
    per-sample assignment.

    Validation invariants:
        * ``assignments`` is non-empty.
        * Every assigned label appears in ``levels`` (closed vocabulary).
        * ``levels`` itself has at least 2 entries (a batch variable with
          one level provides zero degrees of freedom and is meaningless).
    """

    model_config = _CONCEPT_MODEL_CONFIG

    name: _NON_EMPTY_STR = Field(
        ...,
        description=(
            "Name of the batch variable, e.g. 'sequencing_center', "
            "'extraction_kit', 'library_prep_protocol'."
        ),
    )
    levels: tuple[_NON_EMPTY_STR, ...] = Field(
        ...,
        description="Closed vocabulary of allowed batch labels.",
    )
    assignments: dict[str, str] = Field(
        ...,
        description=(
            "Per-sample assignment: maps sample_id (str) to a batch label "
            "(must appear in ``levels``)."
        ),
    )

    @field_validator("levels", mode="after")
    @classmethod
    def _levels_have_at_least_two(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(v) < 2:
            raise ValueError(f"BatchVar.levels must have at least 2 distinct labels, got {len(v)}.")
        if len(set(v)) != len(v):
            raise ValueError("BatchVar.levels must be unique.")
        return v

    @model_validator(mode="after")
    def _assignments_match_levels(self) -> Self:
        if not self.assignments:
            raise ValueError("BatchVar.assignments must be non-empty.")
        unknown = {
            sample_id: label
            for sample_id, label in self.assignments.items()
            if label not in self.levels
        }
        if unknown:
            raise ValueError(
                f"BatchVar.assignments: labels not in ``levels``: {unknown}. "
                f"Known levels: {self.levels}."
            )
        return self

    @property
    def n_samples(self) -> int:
        return len(self.assignments)

    @property
    def n_levels(self) -> int:
        return len(self.levels)


# ---------------------------------------------------------------------------
# ConditioningContext
# ---------------------------------------------------------------------------


class ConditioningContext(BaseModel):
    r"""Conditioning labels for the Riemannian Conditional Flow Matching model.

    Per FINAL_04 section 2.3, the RFM vector field is conditioned on a 64-dim
    vector formed from four 16-dim embeddings concatenated:

    .. math::

        c = [\\,e_{\\text{disease}}\\,;\\, e_{\\text{cohort}}\\,;\\,
             e_{\\text{modality}}\\,;\\, e_{\\text{population}}\\,]
             \\in \\mathbb{R}^{64}.

    This concept stores the *labels* (the inputs to the embedding lookup),
    not the encoded vector. The encoded vector is produced by
    :mod:`microflow.generative.rfm.model` at training and sampling time.

    Classifier-free guidance. During training, the entire conditioning is
    dropped with probability ``cfg_drop_prob`` (default 0.1, per FINAL_04).
    At sampling, the guidance scale ``w`` is swept over ``{1.0, 1.5, 2.0}``;
    a value of 1.0 disables guidance, larger values trade fidelity for
    diversity. The concept records the *training-time* drop probability so
    that audits can confirm what was used.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    disease: _NON_EMPTY_STR = Field(
        ...,
        description="Disease label (e.g. 'IBD', 'UC', 'CD', 'healthy', 'CRC').",
    )
    cohort_id: _NON_EMPTY_STR = Field(
        ...,
        description="Cohort identifier (foreign key to :class:`Cohort`).",
    )
    modality: Modality = Field(
        ...,
        description="Sequencing / omics modality.",
    )
    population: PopulationStratum = Field(
        default="unknown",
        description="Population stratum.",
    )
    cfg_drop_prob: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description=(
            "Probability of dropping the entire conditioning during training "
            "(classifier-free guidance). Default 0.1 per FINAL_04 section 2.3."
        ),
    )
