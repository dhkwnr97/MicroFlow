"""I/O layer: user-data ingestion, validation, normalization, metadata parsing.

This is the boundary between biologist-supplied files and the typed
:mod:`microflow.concepts` ontology. Every function here either *reads*
external data into a concept or *validates* that an in-memory object
satisfies a concept's invariants with biologist-friendly error messages.

Submodules:
    readers: CSV/TSV/BIOM/FASTQ file readers.
    normalize: counts -> relative abundance -> CLR transforms.
    metadata: metadata CSV parsing with controlled-vocab + fuzzy match.
    validators: top-level ``validate()`` orchestrator for the CLI.
"""

from __future__ import annotations

from microflow.io.metadata import (
    canonicalize_country_column,
    canonicalize_disease_column,
    canonicalize_sex_column,
    validate_metadata_columns,
)
from microflow.io.normalize import (
    counts_to_clr,
    counts_to_relative_abundance,
    relative_abundance_to_clr,
)
from microflow.io.readers import (
    read_abundance,
    read_metadata,
)
from microflow.io.validators import (
    ValidationReport,
    validate,
)

__all__ = [
    "ValidationReport",
    "canonicalize_country_column",
    "canonicalize_disease_column",
    "canonicalize_sex_column",
    "counts_to_clr",
    "counts_to_relative_abundance",
    "read_abundance",
    "read_metadata",
    "relative_abundance_to_clr",
    "validate",
    "validate_metadata_columns",
]
