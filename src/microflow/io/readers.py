"""File readers for biologist-supplied inputs.

Accepts:
* **Abundance table**: CSV/TSV in *wide* layout (one row per sample, one
  column per feature, plus a sample-id column) OR *long* layout
  (sample_id, feature_id, count).
* **Metadata table**: CSV/TSV with one row per sample. Required column
  ``sample_id``; optional ``Disease``, ``Country``, ``Age``, ``Sex``,
  ``BMI``, ``Cohort``.
* **BIOM file**: not supported directly here; biologists should pre-export
  to TSV. We provide a clear error path that says so.

The contract: every reader either returns a typed concept or raises a
:class:`microflow.errors.DataSchemaError` with a biologist-friendly
message (file path, offending column, suggested fix).

Wide CSVs are the natural biologist format (Excel-style). We melt them to
long format at the reader boundary so the rest of the package sees the
canonical representation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from microflow.concepts.tables import ASVTable, OTUTable
from microflow.errors import DataSchemaError, wrap_validation_error

__all__ = [
    "read_abundance",
    "read_metadata",
]


def _read_csv_or_tsv(path: Path) -> pd.DataFrame:
    """Read a CSV or TSV file with sniff-based separator detection.

    We trust the file extension first (CSV vs TSV); fall back to ``,`` for
    unknown extensions.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix in {".tsv", ".tab"}:
        sep = "\t"
    elif suffix == ".csv":
        sep = ","
    else:
        # Heuristic: try to read first line and pick the separator with more
        # occurrences.
        with path.open("r", encoding="utf-8") as fh:
            head = fh.readline()
        sep = "\t" if head.count("\t") > head.count(",") else ","
    try:
        df = pd.read_csv(path, sep=sep)
    except pd.errors.ParserError as exc:
        raise DataSchemaError(
            f"Failed to parse {path} as delimited text (sep={sep!r}): {exc}. "
            "Open the file in a text editor and verify it is well-formed CSV/TSV."
        ) from exc
    return df


def _melt_wide_abundance(
    df: pd.DataFrame,
    *,
    sample_id_column: str,
) -> pd.DataFrame:
    """Melt a wide-format abundance frame to long format.

    Wide format: one row per sample. Columns:
        - ``sample_id_column``: sample identifier (any string).
        - all other columns: feature counts (integer-valued).

    The output is long: columns ``(sample_id, feature_id, count)``.
    """
    if sample_id_column not in df.columns:
        raise DataSchemaError(
            f"Wide abundance file is missing required column {sample_id_column!r}. "
            f"Available columns: {list(df.columns)}. "
            f"Pass --sample-id-column to point at the correct column."
        )

    long = df.melt(
        id_vars=[sample_id_column],
        var_name="feature_id",
        value_name="count",
    )
    long = long.rename(columns={sample_id_column: "sample_id"})

    # Drop rows where count is NaN (sparse wide layouts often leave gaps).
    long = long.dropna(subset=["count"])

    # Coerce count to int. If a user supplied floats that look like ints
    # (e.g. ``10.0``), cast them. Genuine non-integer floats will fail
    # downstream at the Pandera schema check, which is the correct error
    # location.
    try:
        long["count"] = long["count"].astype("int64")
    except (ValueError, TypeError):
        # Leave as-is; let the Pandera schema produce the precise error.
        pass

    return long.reset_index(drop=True)


def read_abundance(
    path: str | Path,
    *,
    layout: Literal["wide", "long", "auto"] = "auto",
    feature_kind: Literal["OTU", "ASV"] = "OTU",
    sample_id_column: str = "sample_id",
) -> OTUTable | ASVTable:
    """Read a biologist-supplied abundance table and return a typed concept.

    Args:
        path: Path to the CSV/TSV file.
        layout: ``"wide"`` (one row per sample, one column per feature),
            ``"long"`` (one row per ``(sample, feature)`` pair), or
            ``"auto"`` (heuristic: long if the file has *exactly* the three
            columns ``sample_id``, ``feature_id``, ``count``; otherwise wide).
        feature_kind: Whether the rows represent OTUs (97 percent similarity
            clusters, classic) or ASVs (exact sequence variants from DADA2).
            This drives which concept class is returned.
        sample_id_column: For wide layout, the name of the column holding
            sample identifiers. Default ``"sample_id"``.

    Returns:
        An :class:`OTUTable` or :class:`ASVTable` depending on ``feature_kind``.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        DataSchemaError: The file is malformed, missing required columns,
            or fails the long-format Pandera schema after melting.
    """
    p = Path(path)
    raw = _read_csv_or_tsv(p)

    if layout == "auto":
        expected_long = {"sample_id", "feature_id", "count"}
        if expected_long.issubset(set(raw.columns)):
            layout = "long"
        else:
            layout = "wide"

    if layout == "long":
        # Keep only the three known columns; downstream schema check rejects
        # anything else.
        missing = {"sample_id", "feature_id", "count"} - set(raw.columns)
        if missing:
            raise DataSchemaError(
                f"Long-format abundance file {p} is missing columns: {sorted(missing)}."
            )
        long_df = raw[["sample_id", "feature_id", "count"]].copy()
    else:
        long_df = _melt_wide_abundance(raw, sample_id_column=sample_id_column)

    try:
        if feature_kind == "OTU":
            return OTUTable(counts=long_df)
        return ASVTable(counts=long_df)
    except Exception as exc:  # Pydantic ValidationError or schema error
        from pydantic import ValidationError as _PydValidationError

        if isinstance(exc, _PydValidationError):
            raise wrap_validation_error(exc, prefix=f"abundance file {p}") from exc
        raise


def read_metadata(
    path: str | Path,
    *,
    sample_id_column: str = "sample_id",
) -> pd.DataFrame:
    """Read a metadata CSV/TSV.

    Returns a raw ``pd.DataFrame`` (not a concept) - metadata schemas are
    open-ended (biologists add arbitrary columns) so we do not impose a
    fixed type. The :mod:`microflow.io.metadata` module provides stricter
    validators on top of this for the *known* columns (Disease, Country,
    etc.).

    Args:
        path: Path to the CSV/TSV file.
        sample_id_column: Name of the column that holds sample identifiers.
            Default ``"sample_id"``. The column is renamed to
            ``"sample_id"`` in the returned frame regardless of input name.

    Returns:
        A ``pd.DataFrame`` whose ``sample_id`` column is non-null, unique,
        and string-valued.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        DataSchemaError: Missing sample-id column, non-unique IDs, or
            empty file.
    """
    p = Path(path)
    df = _read_csv_or_tsv(p)
    if df.empty:
        raise DataSchemaError(f"Metadata file {p} is empty.")
    if sample_id_column not in df.columns:
        raise DataSchemaError(
            f"Metadata file {p} is missing required column {sample_id_column!r}. "
            f"Available columns: {list(df.columns)}. "
            "Either rename the column to 'sample_id' or pass --sample-id-column."
        )
    if sample_id_column != "sample_id":
        df = df.rename(columns={sample_id_column: "sample_id"})

    # Coerce sample_id to string (Excel sometimes saves integer-looking IDs
    # as numeric columns).
    df["sample_id"] = df["sample_id"].astype(str)
    if df["sample_id"].isnull().any() or (df["sample_id"].str.strip() == "").any():
        raise DataSchemaError(f"Metadata file {p} has rows with empty or missing sample_id.")
    if df["sample_id"].duplicated().any():
        dups = df.loc[df["sample_id"].duplicated(), "sample_id"].tolist()
        raise DataSchemaError(
            f"Metadata file {p} has duplicate sample_id values: {dups[:5]}{'...' if len(dups) > 5 else ''}."
        )
    return df.reset_index(drop=True)
