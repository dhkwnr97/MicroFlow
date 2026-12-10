"""Typed inputs/outputs of the MCP tools (the boundary between LLM clients and MicroFlow).

Every numeric field of an output model is read from run files (summary.json, parquet
tables) or from the input files themselves; nothing is estimated at the boundary.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from microflow.concepts.design import AnalysisSpec, ContrastSpec

GUIDANCE = (
    "MicroFlow results are RELATIVE (compositional) abundances: say 'higher/lower relative abundance', "
    "never 'more/fewer bacteria'. They are associations, not causation. Cite the q-value (FDR) whenever "
    "you name a clade and the p-value for tests; quote numbers exactly as given and do not compute new "
    "statistics."
)


class InspectResult(BaseModel):
    """What a file looks like and how MicroFlow would read it."""

    path: str
    exists: bool = True
    kind: str | None = Field(None, description="profile table, metadata, bundle, ... as detected")
    format: str | None = Field(
        None, description="detected reader format, e.g. 'metaphlan4', 'biom', 'tsv-wide'"
    )
    n_rows: int | None = None
    n_columns: int | None = None
    columns: list[str] = Field(default_factory=list, description="first columns of a tabular file")
    details: dict[str, Any] = Field(default_factory=dict, description="detector-specific fields")
    messages: list[str] = Field(
        default_factory=list, description="warnings and hints in plain language"
    )


class DesignSuggestion(BaseModel):
    """Proposed contrasts for a profile + metadata pair (always to be confirmed by the user)."""

    profile_path: str
    metadata_path: str | None = None
    spec: AnalysisSpec | None = Field(
        None, description="ready-to-run analysis specification, if one could be built"
    )
    contrasts: list[ContrastSpec] = Field(default_factory=list)
    candidate_strata: list[str] = Field(
        default_factory=list, description="columns that look like study/batch/subject"
    )
    metadata_columns: dict[str, list[str]] = Field(
        default_factory=dict, description="column -> up to 12 example levels"
    )
    notes: list[str] = Field(default_factory=list)
    source: Literal["wizard", "fallback"] = "wizard"


class RunRequest(BaseModel):
    """Everything needed for a full analysis (read -> place on GTDB -> transport flows -> report)."""

    profile_path: str
    metadata_path: str | None = None
    out_dir: str = Field(..., description="new or empty folder for the run")
    spec: AnalysisSpec
    format: str = Field("auto", description="input format; 'auto' detects it")
    sample_column: str | None = None
    gtdb_dir: str | None = Field(
        None, description="GTDB release folder; default $MICROFLOW_DATA/raw/gtdb/release<r>"
    )
    release: str = "226"
    metaphlan_utils: str | None = None
    render_report: bool = True


class ContrastNumbers(BaseModel):
    name: str
    kind: str = "binary"
    n_samples: int | None = None
    n_strata: int | None = None
    dropped_strata: list[str] = Field(default_factory=list)
    covariates: list[str] = Field(default_factory=list)
    permutations: int | None = None
    p_omnibus: float | None = None
    p_omnibus_rank: float | None = Field(
        None, description="typical-sample (stratified rank) omnibus p"
    )
    p_omnibus_combined: float | None = Field(
        None, description="decision p: 2 x min(mean, rank omnibus p)"
    )
    n_edges_q05_rank: int | None = None
    kr_norm: float | None = None
    kr_norm_crossfit: float | None = None
    n_edges_q05: int | None = None
    n_taxa_treebh: int | None = None
    coherence: float | None = None
    coherence_ratio_N2: float | None = None
    coherence_p_N2: float | None = Field(
        None, description="uncalibrated arrangement-null p (secondary)"
    )
    coherence_p_calibrated: float | None = Field(
        None, description="design-calibrated coherence p (primary test)"
    )
    coherence_ratio_noise_median: float | None = None
    concentration: float | None = None
    concentration_tau: float | None = None
    gini: float | None = None
    depth_profile: dict[str, float] = Field(default_factory=dict)
    narrative: list[str] = Field(
        default_factory=list, description="deterministic plain-language sentences"
    )


class RunSummary(BaseModel):
    run_dir: str
    microflow_version: str | None = None
    reference: str | None = None
    created_utc: str | None = None
    n_samples_total: int | None = None
    n_tips: int | None = None
    n_edges: int | None = None
    placed_fraction_median: float | None = None
    placed_fraction_p10: float | None = None
    fdr: float = 0.05
    contrasts: list[ContrastNumbers] = Field(default_factory=list)
    overview: list[str] = Field(default_factory=list)
    shared: list[str] = Field(
        default_factory=list, description="sentences on what the contrasts share (>= 2)"
    )
    shared_fraction_lp: float | None = None
    shared_fraction_core: float | None = None
    caveats: list[str] = Field(default_factory=list)
    report_path: str | None = None
    guidance: str = GUIDANCE


class TopClade(BaseModel):
    edge: int
    clade: str = Field(
        ..., description="GTDB label of the clade below the branch ('~' = part of a taxon)"
    )
    clade_readable: str
    direction: Literal["higher", "lower"]
    direction_text: str = Field(
        ..., description="e.g. 'higher in cases' or 'lower with increasing age'"
    )
    flow: float = Field(
        ..., description="difference in relative abundance (fraction; x100 = percentage points)"
    )
    change_text: str = Field(..., description="flow formatted as percentage points")
    q_bh: float | None = None
    p_gpd: float | None = None
    n_tips: int | None = None
    kr_contribution: float | None = None


class TopCladesResult(BaseModel):
    run_dir: str
    contrast: str
    fdr: float
    n_significant_top: int = Field(
        ..., description="significant top-of-lineage clades (q_bh <= fdr)"
    )
    clades: list[TopClade] = Field(default_factory=list)
    note: str = ""
    guidance: str = GUIDANCE


class ReportResult(BaseModel):
    run_dir: str
    report_path: str
    size_bytes: int
    markdown_summary: str


class AtlasComparison(BaseModel):
    run_dir: str
    atlas_dir: str
    available: bool
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    message: str = ""
    guidance: str = GUIDANCE


class ExplainResult(BaseModel):
    run_dir: str
    contrast: str
    text: str
    source: Literal["llm", "cache", "deterministic"]
    reason: str = ""
    guidance: str = GUIDANCE
