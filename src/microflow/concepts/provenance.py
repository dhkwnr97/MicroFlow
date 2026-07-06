"""Content-hash, QC, provenance, and manifest concepts.

This module is the *foundation* of the concept ontology - every other concept
that crosses an MCP boundary or writes an artifact ultimately depends on the
types defined here:

* ``CacheKey`` - SHA-256 content hash, used as the cache identity for every
  MCP tool call (see ``.claude/rules/mcp-server-conventions.md`` line 46).
* ``QCStatus`` - quality-control verdict attached to a pipeline step.
* ``ProvenanceRecord`` - per-artifact reproducibility record. Mirrors the
  TOML schema in ``.claude/rules/data-cache-manifest.md`` lines 29-56
  (nested tables ``[provenance]``, ``[backend_snapshot]``,
  ``[pipeline_versions]``, ``[reproducibility]``).
* ``ManifestRecord`` - bundled-asset entry (Greengenes2 tree, MGM weights,
  production checkpoint, ...). HTTPS-only.

All concepts are immutable (``frozen=True``), strict (``strict=True``,
``extra='forbid'``), and validate on assignment - if you find yourself
wanting to mutate a concept in place, build a new one with
``model_copy(update=...)`` instead.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

__all__ = [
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
]


# ---------------------------------------------------------------------------
# Shared annotated types
# ---------------------------------------------------------------------------


_SHA256_HEX_PATTERN: Final[str] = r"^[0-9a-f]{64}$"

SHA256Digest = Annotated[
    str,
    StringConstraints(
        pattern=_SHA256_HEX_PATTERN,
        min_length=64,
        max_length=64,
    ),
]
"""Lowercase hexadecimal SHA-256 digest (64 characters)."""


def _require_utc(v: datetime) -> datetime:
    """Reject naive and non-UTC datetimes.

    Provenance and QC timestamps MUST be UTC so audit trails compare cleanly
    across collaborators in different timezones. See
    ``.claude/rules/data-cache-manifest.md`` line 32 (``created_at`` ISO-8601 Z).
    """
    if v.tzinfo is None:
        raise ValueError("datetime must be timezone-aware (UTC required)")
    if v.utcoffset() != timedelta(0):
        raise ValueError(f"datetime must be UTC (offset 0), got offset {v.utcoffset()}")
    return v


UtcDatetime = Annotated[datetime, AfterValidator(_require_utc)]
"""Timezone-aware UTC ``datetime``. Rejects naive and non-UTC offsets."""


# Pattern allowing https:// followed by at least one non-whitespace character.
_HTTPS_URL_PATTERN: Final[str] = r"^https://\S+$"

HttpsUrl = Annotated[
    str,
    StringConstraints(pattern=_HTTPS_URL_PATTERN, min_length=10),
]
"""URL string that must start with ``https://``."""


# Shared model configuration: strict, frozen, no extras, validate on assignment.
# We repeat the same ConfigDict on each concept for explicitness rather than
# inheriting from a shared base - inheritance creates surprising interactions
# with Pydantic's generic-type machinery and ``model_rebuild`` semantics.
_CONCEPT_MODEL_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
)


# ---------------------------------------------------------------------------
# CacheKey
# ---------------------------------------------------------------------------


class CacheKey(BaseModel):
    """Content-hash cache identity for an MCP tool call or an artifact.

    The cache key is a SHA-256 over the *canonicalized* JSON of the tool's
    input model. Canonicalization (sorted keys, compact separators, JSON
    mode for non-trivial Python types) is what makes the digest deterministic
    across Python sessions, machines, and minor Pydantic versions.

    Use :meth:`from_payload` to compute a key from a Pydantic input model or a
    plain JSON-compatible dict. Use :meth:`to_filename` to build a
    deterministic cache filename ``"{prefix}-{digest[:16]}{suffix}"``.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    algorithm: Literal["sha256"] = Field(
        default="sha256",
        description="Hash algorithm. Only sha256 is supported.",
    )
    digest: SHA256Digest = Field(
        ...,
        description="Lowercase hexadecimal SHA-256 digest (64 characters).",
    )

    @classmethod
    def from_payload(cls, payload: BaseModel | dict[str, Any]) -> Self:
        """Compute a deterministic cache key from a Pydantic model or a dict.

        Canonicalization steps (in order):
        1. Pydantic model -> dump in JSON mode so ``datetime``, ``Path``,
           ``UUID`` and similar non-JSON-native types become their JSON
           representations.
        2. ``json.dumps`` with ``sort_keys=True`` and compact ``(',', ':')``
           separators so dict-key insertion order does not influence the digest.
        3. ``default=str`` for any remaining un-serializable leaf
           (for example, an ``Enum`` member).

        Args:
            payload: A Pydantic ``BaseModel`` instance OR a JSON-compatible
                dict. Other types raise ``TypeError`` - we refuse to silently
                hash arbitrary Python objects because their string repr is
                not portable.

        Returns:
            A ``CacheKey`` whose ``digest`` is the canonical SHA-256.

        Raises:
            TypeError: ``payload`` is neither a Pydantic model nor a dict.
        """
        if isinstance(payload, BaseModel):
            data: Any = payload.model_dump(mode="json")
        elif isinstance(payload, dict):
            data = payload
        else:
            raise TypeError(
                "CacheKey.from_payload: expected pydantic.BaseModel or dict, "
                f"got {type(payload).__name__}"
            )
        canonical = json.dumps(
            data,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return cls(digest=digest)

    def to_filename(self, prefix: str, suffix: str = ".parquet") -> str:
        """Render a deterministic cache filename.

        Args:
            prefix: Stable prefix (typically the tool or artifact kind).
            suffix: File extension including the dot. Default ``".parquet"``.

        Returns:
            ``f"{prefix}-{digest[:16]}{suffix}"``. 16 hex chars is the
            collision-resistant short form used across the manifest tooling.
        """
        return f"{prefix}-{self.digest[:16]}{suffix}"


# ---------------------------------------------------------------------------
# QCStatus
# ---------------------------------------------------------------------------


QCVerdict = Literal["pass", "warn", "fail"]


class QCStatus(BaseModel):
    """Quality-control verdict attached to a pipeline step.

    Carried into the final report. A ``"fail"`` here halts the pipeline; a
    ``"warn"`` surfaces a yellow banner in the report (e.g., Greengenes2
    placement-failure rate above 5 percent).
    """

    model_config = _CONCEPT_MODEL_CONFIG

    step: str = Field(
        ...,
        min_length=1,
        description=(
            "Pipeline step that produced this QC verdict, e.g. "
            "'greengenes2_placement', 'debias_m', 'conformal_calibration'."
        ),
    )
    status: QCVerdict = Field(
        ...,
        description="Pass / warn / fail verdict.",
    )
    metrics: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Numerical thresholds checked at this step. Every value must be "
            "finite - NaN and infinity are rejected because they silently "
            "poison downstream comparisons and reports."
        ),
    )
    message: str = Field(
        ...,
        min_length=1,
        description="Human-readable explanation of the verdict.",
    )
    timestamp: UtcDatetime = Field(
        ...,
        description="Time the QC check ran (UTC, timezone-aware).",
    )

    @field_validator("metrics")
    @classmethod
    def _metrics_must_be_finite(cls, v: dict[str, float]) -> dict[str, float]:
        for name, value in v.items():
            if not math.isfinite(value):
                raise ValueError(f"QCStatus.metrics[{name!r}] must be finite, got {value!r}")
        return v


# ---------------------------------------------------------------------------
# Nested provenance components
# ---------------------------------------------------------------------------


class ProvenanceInfo(BaseModel):
    """Inner ``[provenance]`` table of ``ProvenanceRecord``.

    Identifies *which tool* produced an artifact. ``input_hash`` is the
    SHA-256 of the canonical JSON of the tool's input model - the same value
    as :class:`CacheKey.digest` computed via :meth:`CacheKey.from_payload`.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    server: str = Field(
        ...,
        min_length=1,
        description=(
            "MCP server module or processing tool, e.g. 'db_gmrepo', "
            "'preprocessing.dada2', 'embed_mgm'."
        ),
    )
    server_version: str = Field(
        ...,
        min_length=1,
        description="Semver of the server / tool that produced the artifact.",
    )
    tool_call: str = Field(
        ...,
        min_length=1,
        description="Tool function name (snake_case verb_noun).",
    )
    input_hash: SHA256Digest = Field(
        ...,
        description="SHA-256 of canonical-JSON input model (CacheKey.digest).",
    )


class BackendSnapshot(BaseModel):
    """Inner ``[backend_snapshot]`` table.

    Present only for tools that read from an external public database
    (GMrepo, MicrobeAtlas, HLRMDB, ...). Pure transformations (CLR,
    embedding, classifier) leave ``backend_snapshot`` as ``None``.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    source: str = Field(
        ...,
        min_length=1,
        description="Backend name and version label, e.g. 'GMrepo v3'.",
    )
    snapshot_date: date = Field(
        ...,
        description="Snapshot date (ISO 8601 yyyy-mm-dd) of the public database.",
    )
    backend_version: str = Field(
        ...,
        min_length=1,
        description="External backend version string, e.g. '3.0' for GMrepo.",
    )


class PipelineVersions(BaseModel):
    """Inner ``[pipeline_versions]`` table.

    Tracks the version of every bioinformatics tool that touched the
    artifact. Each field is optional - record only the tools that ran.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    greengenes2: str | None = Field(
        default=None,
        description="Greengenes2 release tag (e.g. '2024.09').",
    )
    mgm_weights_sha256: SHA256Digest | None = Field(
        default=None,
        description="SHA-256 of MGM ONNX weights file in use.",
    )
    debias_m: str | None = Field(
        default=None,
        description="DEBIAS-M version (semver).",
    )
    qiime2_image: str | None = Field(
        default=None,
        description="QIIME 2 Docker image tag, e.g. 'qiime2/core:2024.10'.",
    )
    metaphlan: str | None = Field(
        default=None,
        description="MetaPhlAn version, e.g. '4.1.0'.",
    )


class ReproducibilityInfo(BaseModel):
    """Inner ``[reproducibility]`` table.

    Records the seeds and lock-file hash needed to reproduce the artifact.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    numpy_random_seed: int | None = Field(
        default=None,
        description="Seed passed to ``numpy.random.default_rng``.",
    )
    torch_generator_seed: int | None = Field(
        default=None,
        description="Seed passed to ``torch.manual_seed``.",
    )
    uv_lock_sha256: SHA256Digest | None = Field(
        default=None,
        description="SHA-256 of ``uv.lock`` at run time.",
    )


# ---------------------------------------------------------------------------
# ProvenanceRecord
# ---------------------------------------------------------------------------


class ProvenanceRecord(BaseModel):
    """Per-artifact reproducibility record.

    Mirrors ``.claude/rules/data-cache-manifest.md`` lines 29-56 verbatim::

        artifact_path = "..."
        artifact_sha256 = "..."
        created_at = "...Z"

        [provenance]
          server = "..."
          server_version = "..."
          tool_call = "..."
          input_hash = "..."

        [backend_snapshot]
          source = "..."
          snapshot_date = "..."
          backend_version = "..."

        [pipeline_versions]
          greengenes2 = "..."
          mgm_weights_sha256 = "..."
          debias_m = "..."
          qiime2_image = "..."
          metaphlan = "..."

        [reproducibility]
          numpy_random_seed = 0
          torch_generator_seed = 0
          uv_lock_sha256 = "..."

    Every artifact under ``data/processed/`` MUST be accompanied by one of
    these. The read-after-write check (rule line 58) compares the disk-side
    hash to ``artifact_sha256`` - a mismatch quarantines the artifact and
    aborts the run.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    artifact_path: str = Field(
        ...,
        min_length=1,
        description="Relative path of the artifact under the data tree.",
    )
    artifact_sha256: SHA256Digest = Field(
        ...,
        description="SHA-256 of the on-disk artifact (computed post-write).",
    )
    created_at: UtcDatetime = Field(
        ...,
        description="Creation timestamp (UTC, timezone-aware).",
    )

    provenance: ProvenanceInfo = Field(
        ...,
        description="Which tool produced this artifact and from what input.",
    )
    backend_snapshot: BackendSnapshot | None = Field(
        default=None,
        description=(
            "External-database snapshot info. ``None`` for pure transformations "
            "(CLR, embedding, classifier) that do not call public APIs."
        ),
    )
    pipeline_versions: PipelineVersions = Field(
        default_factory=PipelineVersions,
        description="Versions of every bioinformatics tool that ran.",
    )
    reproducibility: ReproducibilityInfo = Field(
        default_factory=ReproducibilityInfo,
        description="Seeds and lock-file hash for deterministic re-runs.",
    )

    @model_validator(mode="after")
    def _no_circular_dependency(self) -> Self:
        """``artifact_sha256`` must differ from ``provenance.input_hash``.

        Equal hashes would mean the tool's output is bit-identical to its
        input - either a no-op tool (we should not be emitting a record for
        it) or a confused implementation that swapped the two digests at
        write time. Both cases are bugs.
        """
        if self.artifact_sha256 == self.provenance.input_hash:
            raise ValueError(
                "ProvenanceRecord: artifact_sha256 must differ from "
                "provenance.input_hash (output==input implies a no-op tool "
                "or a bug)."
            )
        return self


# ---------------------------------------------------------------------------
# ManifestRecord
# ---------------------------------------------------------------------------


class ManifestRecord(BaseModel):
    """Entry in ``microflow/assets/manifest.toml``.

    Describes a bundled / lazy-downloaded artifact (Greengenes2 tree, MGM
    weights, the A5 production checkpoint, ...). Every artifact listed here
    is verified against its SHA-256 on first use. HTTPS is enforced -
    downloading a model checkpoint over plain HTTP would let a network
    attacker swap the weights silently.

    Note on the ``size_bytes`` field: the public Python name is
    ``size_bytes`` to avoid shadowing the ``bytes`` builtin. For TOML
    serialization (where the natural key is ``bytes``) the field carries
    an alias ``"bytes"`` and ``populate_by_name=True`` lets construction
    accept either name.
    """

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        validate_assignment=True,
        populate_by_name=True,
    )

    name: str = Field(
        ...,
        min_length=1,
        description="Logical artifact name (filename or alias).",
    )
    version: str = Field(
        ...,
        min_length=1,
        description="Semver or release tag of the artifact.",
    )
    url: HttpsUrl = Field(
        ...,
        description="HTTPS URL the artifact is downloaded from.",
    )
    algorithm: Literal["sha256"] = Field(
        default="sha256",
        description="Hash algorithm. Only sha256 is supported.",
    )
    digest: SHA256Digest = Field(
        ...,
        description="SHA-256 of the artifact bytes.",
    )
    size_bytes: int = Field(
        ...,
        gt=0,
        description="Artifact size in bytes (must be positive).",
        alias="bytes",
    )
    purpose: str = Field(
        ...,
        min_length=1,
        description="One-line human note: why is this artifact bundled.",
    )
