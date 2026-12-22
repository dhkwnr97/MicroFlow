"""Typed analysis specifications (the contract between wizard, CLI, API and MCP tools)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

# Pre-specified oral modules (PRD section 6.3).  Genus lists follow the two
# literature-defined consortia: an upper-GI / oral-mucosal, largely aerotolerant
# saccharolytic group (Streptococcus, Veillonella, Actinomyces, Rothia, ...;
# PPI- and low-load-associated: Jackson 2016, Imhann 2016, Nishijima 2025) and a
# periodontal, asaccharolytic anaerobic group enriched in CRC (Fusobacterium,
# Parvimonas, Peptostreptococcus, Porphyromonas, Gemella; Wirbel 2019,
# Conde-Perez 2024, Lowenmark 2024).  GTDB r226 genus names.
# DRAFT until the pre-registration lock (PRD T3.1): genera whose gut residents are
# not oral-typical (e.g. Dialister, Prevotella sensu GTDB) are deliberately left out.
DEFAULT_MODULES: dict[str, list[str]] = {
    "oral_upperGI": [
        "Streptococcus",
        "Veillonella",
        "Actinomyces",
        "Rothia",
        "Haemophilus_D",
        "Granulicatella",
    ],
    "oral_periodontal": [
        "Fusobacterium",
        "Parvimonas",
        "Peptostreptococcus",
        "Porphyromonas",
        "Gemella",
    ],
}


class ContrastSpec(BaseModel):
    """One comparison to analyse.

    kind:
      binary      case_values vs control_values of ``variable``
      continuous  numeric ``variable`` (per-unit transport)
      ordinal     ``levels`` in order; scores 0..K-1 (trend)
      paired      ``variable`` holds two time levels (control_values = before,
                  case_values = after); ``stratum`` must identify the subject
    stratum: metadata column with the study / batch (or subject for paired
             designs).  None = all samples form one stratum.
    """

    name: str
    variable: str
    kind: Literal["binary", "continuous", "ordinal", "paired"] = "binary"
    case_values: list[str] = Field(default_factory=list)
    control_values: list[str] = Field(default_factory=list)
    levels: list[str] = Field(default_factory=list)
    stratum: str | None = None
    predict_study: bool = False
    covariates: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> ContrastSpec:
        if self.kind in ("binary", "paired") and (not self.case_values or not self.control_values):
            raise ValueError(f"{self.kind} contrast needs case_values and control_values")
        if self.kind == "ordinal" and len(self.levels) < 3:
            raise ValueError("ordinal contrast needs at least 3 ordered levels")
        if self.kind == "paired" and not self.stratum:
            raise ValueError("paired contrast needs stratum = subject column")
        if self.predict_study and (self.kind != "binary" or not self.stratum):
            raise ValueError(
                "predict_study requires a binary contrast with independent studies as strata"
            )
        if self.kind == "paired" and self.covariates:
            raise ValueError(
                "paired contrasts compare each subject with itself, so subject-level covariates "
                "are already controlled; time-varying covariates are not supported (each subject "
                "has 2 samples, leaving no residual degrees of freedom for stratum-specific slopes)"
            )
        return self


class AnalysisSpec(BaseModel):
    contrasts: list[ContrastSpec]
    permutations: int = Field(9999, ge=99)
    seed: int = 20261129
    # One significance level for every decision in a run (METHODS 4.6): ``alpha`` for single tests
    # (overall omnibus decision, modules, coherence, atlas gating) and, unless set separately, the
    # same value as the false discovery rate of the branch (BH) and taxon (TreeBH) lists.
    alpha: float = Field(0.05, gt=0, lt=1)
    fdr: float | None = Field(None, gt=0, lt=1)
    tau: float = Field(0.1, gt=0, lt=1)
    concentration_permutations: int = Field(999, ge=99)
    coherence_permutations: int = Field(199, ge=19)
    crossfit_splits: int = Field(10, ge=0)  # 0 = skip the cross-fitted magnitude
    min_placed_fraction: float = Field(0.5, ge=0, le=1)
    min_test_prevalence: float = Field(
        0.05, ge=0, lt=1
    )  # branches present in fewer samples are not tested
    pc_u: int | None = None
    rank_test: bool = (
        True  # studentised stratified rank check beside the mean tests (binary contrasts)
    )
    modules: dict[str, list[str]] = Field(default_factory=lambda: dict(DEFAULT_MODULES))

    @model_validator(mode="after")
    def _levels(self) -> AnalysisSpec:
        if self.fdr is None:
            self.fdr = self.alpha
        return self
