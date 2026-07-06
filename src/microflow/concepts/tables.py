r"""Abundance tables and feature-entity concepts (v5 ontology).

This module exposes two structurally different families:

1. **Long-format abundance tables**: ``OTUTable`` and ``ASVTable``. Each wraps
   a Pandera-validated ``pd.DataFrame`` with columns
   ``(sample_id, feature_id, count)``. The composite primary key
   ``(sample_id, feature_id)`` is uniqueness-enforced - a duplicate row
   indicates a merge bug and is rejected at construction.

   Why long format (rather than the wide sample-by-feature matrix biologists
   usually supply)? Pandera's ``DataFrameModel`` API is column-named, which
   does not play well with a variable feature-count column space. Long form
   is the canonical *storage* representation; ``OTUTable.to_wide()`` produces
   the dense matrix on demand for downstream vectorization.

   Why are ``OTUTable`` and ``ASVTable`` *distinct* types instead of a single
   ``AbundanceTable(feature_kind: Literal["OTU", "ASV"])``? Because the
   downstream interpretation differs - OTUs are 97 percent similarity clusters
   that average over closely related taxa; ASVs are exact sequence variants
   from DADA2. Functions expecting one *should not* silently accept the other.
   The Python type system enforces this only when they are distinct
   ``BaseModel`` subclasses. (See ``CLAUDE.md`` 'Common confusions'.)

2. **Feature-entity concept**: ``Genus``. A single genus-level identifier
   with optional lineage and NCBI taxid. In v5 the Greengenes2 phylogenetic
   node link collapsed into the lineage string (the dedicated
   ``GreengenesNodeID`` / ``PhyloDistance`` types were removed).

v5 alignment note. The earlier FINAL/v4 framing also exposed ``MAG``,
``BGC``, ``ARG`` (long-read entities) under this module. v5 removes the
long-read modality entirely (`v5_00 critic-2`), so those types and their
helpers are deleted. Re-introducing them requires the long-read modality
to come back into program scope.

Mutability note. ``pd.DataFrame`` is fundamentally mutable, so ``frozen=True``
on the concept prevents *attribute reassignment* (``otu.counts = new_df``) but
not *in-place mutation* (``otu.counts.iloc[0, 2] = -1``). The
``.claude/rules/data-cache-manifest.md`` read-after-write SHA-256 check (rule
lines 58-62) is the safety net against the latter. Do not rely on the type
system alone.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Final, Literal

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

__all__ = [
    "ASVTable",
    "Genus",
    "OTUTable",
]


_CONCEPT_MODEL_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
)

# Concepts that hold a ``pd.DataFrame`` need ``arbitrary_types_allowed`` since
# pandas types are not in Pydantic's built-in core. The DataFrame contents are
# validated through Pandera in a ``field_validator`` rather than through
# Pydantic's type system.
_DATAFRAME_CONCEPT_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)


# ---------------------------------------------------------------------------
# Pandera schema for long-format counts
# ---------------------------------------------------------------------------


class _AbundanceLongCountsSchema(pa.DataFrameModel):
    """Long-format abundance table with INTEGER counts.

    Schema enforced by Pandera:
        sample_id: non-null string, no whitespace allowed in the token.
        feature_id: non-null string, no whitespace allowed.
        count: non-null integer, ``>= 0``.
        Composite primary key ``(sample_id, feature_id)`` is unique.
        No extra columns permitted (``strict=True``).

    Rejects three classes of silent bug:
        - negative counts (sequencing pipeline glitch),
        - float-where-int-expected (CSV parser inferred wrong dtype),
        - duplicate (sample_id, feature_id) rows (merge gone wrong).
    """

    sample_id: Series[str] = pa.Field(
        nullable=False,
        str_matches=r"^\S+$",
        description="Sample identifier; non-empty, no whitespace.",
    )
    feature_id: Series[str] = pa.Field(
        nullable=False,
        str_matches=r"^\S+$",
        description="Feature (OTU/ASV) identifier; non-empty, no whitespace.",
    )
    count: Series[int] = pa.Field(
        nullable=False,
        ge=0,
        description="Raw count; non-negative integer.",
    )

    class Config:
        strict = True
        coerce = False
        unique: ClassVar[list[str]] = ["sample_id", "feature_id"]


def _validate_long_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Run Pandera validation; convert any error into a Pydantic-friendly ValueError.

    Using ``lazy=True`` so we collect *all* schema violations in one shot,
    which gives biologists a single readable error report rather than the
    fail-fast death-by-thousand-cuts experience. We catch both ``SchemaError``
    (eager-mode, single violation) and ``SchemaErrors`` (lazy-mode, multiple
    violations) to be robust against future Pandera changes.
    """
    try:
        validated = _AbundanceLongCountsSchema.validate(df, lazy=True)
    except (pa.errors.SchemaError, pa.errors.SchemaErrors) as exc:
        raise ValueError(f"Long-format counts schema violation:\n{exc!s}") from exc
    # Defensive copy so downstream in-place mutation by callers does not
    # silently change the concept's internal state.
    return validated.copy(deep=True)


# ---------------------------------------------------------------------------
# OTUTable / ASVTable
# ---------------------------------------------------------------------------


class _LongCountsTable(BaseModel):
    r"""Abstract base for long-format count tables.

    Carries the ``counts`` DataFrame field, its Pandera schema validator, and
    the read-only helpers (``to_wide``, ``sample_ids``, ``feature_ids``,
    ``n_samples``, ``n_features``). Concrete subclasses ``OTUTable`` and
    ``ASVTable`` differ only in the ``feature_kind`` literal so the Python
    type system can keep them distinct.

    Not exported - downstream code interacts with ``OTUTable`` and ``ASVTable``
    directly. The class is named with a leading underscore for that reason.
    """

    model_config = _DATAFRAME_CONCEPT_CONFIG

    counts: pd.DataFrame = Field(
        ...,
        description=(
            "Long-format counts: columns (sample_id, feature_id, count). "
            "Validated by ``_AbundanceLongCountsSchema``."
        ),
    )

    @field_validator("counts", mode="after")
    @classmethod
    def _validate_counts(cls, v: pd.DataFrame) -> pd.DataFrame:
        return _validate_long_counts(v)

    def to_wide(self) -> pd.DataFrame:
        r"""Pivot the long-format table to a ``samples x features`` dense matrix.

        Missing ``(sample_id, feature_id)`` pairs are filled with ``0``
        (unobserved features carry zero count by convention).

        Returns:
            A ``pd.DataFrame`` with ``sample_id`` as the row index, sorted
            ``feature_id`` values as the column index, and integer count
            values. Order of rows and columns is sorted so the result is
            deterministic for a given input - which matters because the
            wide-form matrix may be hashed into a ``CacheKey`` downstream.
        """
        wide = self.counts.pivot_table(
            index="sample_id",
            columns="feature_id",
            values="count",
            fill_value=0,
            aggfunc="sum",
        )
        wide = wide.sort_index().sort_index(axis=1)
        return wide.astype(int)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        r"""Sorted unique sample identifiers."""
        return tuple(sorted(self.counts["sample_id"].unique()))

    @property
    def feature_ids(self) -> tuple[str, ...]:
        r"""Sorted unique feature identifiers."""
        return tuple(sorted(self.counts["feature_id"].unique()))

    @property
    def n_samples(self) -> int:
        r"""Number of distinct samples in the table."""
        return int(self.counts["sample_id"].nunique())

    @property
    def n_features(self) -> int:
        r"""Number of distinct features in the table."""
        return int(self.counts["feature_id"].nunique())


class OTUTable(_LongCountsTable):
    r"""Operational Taxonomic Unit abundance table.

    OTUs are taxonomic units defined by clustering 16S sequences at a fixed
    similarity threshold (97 percent is canonical). Each ``feature_id`` here
    is an OTU identifier.

    Compare ``ASVTable`` which uses exact sequence variants from DADA2 -
    these are *not* interchangeable at the type level (see
    ``CLAUDE.md`` 'Common confusions'). The two concrete classes are siblings
    that share ``_LongCountsTable`` as a base, so ``isinstance(otu, ASVTable)``
    is False even though they have identical storage.
    """

    feature_kind: Literal["OTU"] = Field(
        default="OTU",
        description="Type tag - locked to 'OTU' for this concept.",
    )


class ASVTable(_LongCountsTable):
    r"""Amplicon Sequence Variant abundance table.

    ASVs are exact sequence variants resolved by DADA2 (or equivalent
    denoising). Each ``feature_id`` here is an ASV identifier (typically the
    SHA-1 of the sequence or a serial ID).

    Distinct from ``OTUTable`` at the type level - functions that expect one
    must not silently accept the other.
    """

    feature_kind: Literal["ASV"] = Field(
        default="ASV",
        description="Type tag - locked to 'ASV' for this concept.",
    )


# ---------------------------------------------------------------------------
# Genus
# ---------------------------------------------------------------------------


_NON_EMPTY_STR = Annotated[
    str,
    StringConstraints(min_length=1, strip_whitespace=False),
]


class Genus(BaseModel):
    r"""A single genus-level taxonomic entity.

    Used as the semantic anchor for ``feature_id`` when the feature is a
    genus-level abundance summary, and as a node in the Greengenes2-aligned
    feature catalog. In v5 the dedicated Greengenes2 node-id type was
    collapsed into the ``lineage`` string field (which already encodes the
    full taxonomy in QIIME-2 ``k__...; p__...`` format).
    """

    model_config = _CONCEPT_MODEL_CONFIG

    name: _NON_EMPTY_STR = Field(
        ...,
        description="Genus name, e.g. 'Bacteroides', 'Faecalibacterium'.",
    )
    ncbi_taxid: int | None = Field(
        default=None,
        gt=0,
        description="NCBI Taxonomy ID (positive integer). None if unmapped.",
    )
    lineage: _NON_EMPTY_STR | None = Field(
        default=None,
        description=(
            "Full taxonomic lineage in QIIME 2 'k__...; p__...' format, "
            "or None if only the genus label is known. Carries the "
            "Greengenes2 phylogenetic placement implicitly."
        ),
    )
