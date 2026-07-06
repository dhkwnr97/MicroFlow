"""Pydantic concept ontology - the typed boundary of MicroFlow (v6).

Every public function in the package accepts and returns a concept defined
here. ``dict[str, Any]`` is forbidden at module boundaries.

v6 ontology: the v5 base set + three OT-native types added at v6
(``TreeOTDistance``, ``TransportPlan``, ``PopulationCoordinate``) so the
closed-form transport engine's outputs cross MCP-server boundaries with type
safety (``v6_00 §4``). ``EmbeddingVector`` / ``LatentVector`` remain defined for
the optional generator's latent geometry.

Submodules:
    provenance: ProvenanceRecord, CacheKey, ManifestRecord, QCStatus, ...
    tables:     OTUTable, ASVTable, Genus
    transforms: RelativeAbundance, CLRTransformed, BetaDiversity
    transport:  TreeOTDistance, TransportPlan, PopulationCoordinate (v6 +3)
    samples:    Cohort, BatchVar, ConditioningContext, Modality, PopulationStratum
    learning:   EmbeddingVector, LatentVector (optional-generator latents)
    prediction: Prediction, ConformalPredictionSet, SHAPExplanation
    analyst:    AnalystOutput, BiomarkerInterpretation, Citation, ConfidenceCaveat

Design rule: every concept is ``strict=True``, ``frozen=True``,
``extra='forbid'``, ``validate_assignment=True``. To "modify" a concept,
build a new one via ``model_copy(update={...})``.
"""

from __future__ import annotations

from microflow.concepts.analyst import (
    AnalystOutput,
    BiomarkerDirection,
    BiomarkerInterpretation,
    Citation,
    ConfidenceCaveat,
)
from microflow.concepts.learning import (
    EmbeddingVector,
    LatentVector,
)
from microflow.concepts.prediction import (
    ConformalPredictionSet,
    CoverageInterpretation,
    Prediction,
    SHAPExplanation,
)
from microflow.concepts.provenance import (
    BackendSnapshot,
    CacheKey,
    HttpsUrl,
    ManifestRecord,
    PipelineVersions,
    ProvenanceInfo,
    ProvenanceRecord,
    QCStatus,
    QCVerdict,
    ReproducibilityInfo,
    SHA256Digest,
    UtcDatetime,
)
from microflow.concepts.samples import (
    BatchVar,
    Cohort,
    ConditioningContext,
    Modality,
    PopulationStratum,
)
from microflow.concepts.tables import (
    ASVTable,
    Genus,
    OTUTable,
)
from microflow.concepts.transforms import (
    BetaDiversity,
    BetaDiversityMetric,
    CLRTransformed,
    RelativeAbundance,
)
from microflow.concepts.transport import (
    PopulationCoordinate,
    TransportPlan,
    TreeOTDistance,
)

__all__ = [
    # provenance
    "BackendSnapshot",
    "CacheKey",
    "HttpsUrl",
    "ManifestRecord",
    "PipelineVersions",
    "ProvenanceInfo",
    "ProvenanceRecord",
    "QCStatus",
    "QCVerdict",
    "ReproducibilityInfo",
    "SHA256Digest",
    "UtcDatetime",
    # tables
    "ASVTable",
    "Genus",
    "OTUTable",
    # transforms
    "BetaDiversity",
    "BetaDiversityMetric",
    "CLRTransformed",
    "RelativeAbundance",
    # transport - OT-native (v6 +3)
    "PopulationCoordinate",
    "TransportPlan",
    "TreeOTDistance",
    # samples
    "BatchVar",
    "Cohort",
    "ConditioningContext",
    "Modality",
    "PopulationStratum",
    # learning (optional-generator latents)
    "EmbeddingVector",
    "LatentVector",
    # prediction
    "ConformalPredictionSet",
    "CoverageInterpretation",
    "Prediction",
    "SHAPExplanation",
    # analyst
    "AnalystOutput",
    "BiomarkerDirection",
    "BiomarkerInterpretation",
    "Citation",
    "ConfidenceCaveat",
]
