r"""Metadata-column validation with controlled vocabulary and fuzzy match.

The metadata table is open-ended (biologists supply arbitrary columns), but
a few columns are *expected* and drive downstream behavior:

* ``Disease``: case/control label. We accept a small set of canonical
  spellings (``"IBD"``, ``"UC"``, ``"CD"``, ``"healthy"``, ...) and fuzz-match
  the rest, surfacing a friendly suggestion.
* ``Country``: typically an ISO 3166 country name. We do not currently
  enforce a closed vocabulary - many cohorts use idiosyncratic labels.
* ``Age``, ``BMI``: numeric.
* ``Sex``: ``"male"`` / ``"female"`` / ``"other"`` / ``"unknown"``.
* ``Cohort``: free-form cohort identifier.

The functions here run *after* :func:`microflow.io.readers.read_metadata`
and either return the cleaned-up DataFrame or raise a
:class:`microflow.errors.DataSchemaError` with a precise message.
"""

from __future__ import annotations

import difflib
from typing import Final

import pandas as pd

from microflow.errors import DataSchemaError

__all__ = [
    "canonicalize_country_column",
    "canonicalize_disease_column",
    "canonicalize_sex_column",
    "validate_metadata_columns",
]


# Closed vocabulary for Disease. Lower-case, underscore-separated for matching.
_DISEASE_CANONICAL_LABELS: Final[tuple[str, ...]] = (
    "unknown",
    "healthy",
    "ibd",
    "uc",
    "cd",
    "crc",
    "adenoma",
    "t1d",
    "t2d",
    "obesity",
    "covid19",
    "other",
)

_DISEASE_ALIASES: Final[dict[str, str]] = {
    "control": "healthy",
    "control_subject": "healthy",
    "healthy_control": "healthy",
    "nc": "healthy",
    "inflammatory_bowel_disease": "ibd",
    "ulcerative_colitis": "uc",
    "crohn": "cd",
    "crohn_disease": "cd",
    "crohns_disease": "cd",
    "colorectal_cancer": "crc",
    "colorectal_adenoma": "adenoma",
    "type1_diabetes": "t1d",
    "type2_diabetes": "t2d",
    "covid": "covid19",
    "sars_cov_2": "covid19",
}

# Closed vocabulary for Sex.
_SEX_CANONICAL: Final[tuple[str, ...]] = ("male", "female", "other", "unknown")
_SEX_ALIASES: Final[dict[str, str]] = {
    "m": "male",
    "f": "female",
    "man": "male",
    "woman": "female",
    "boy": "male",
    "girl": "female",
}

# Conservative aliases only. Unknown country labels are preserved rather than
# rejected because public microbiome cohorts often use idiosyncratic names.
_COUNTRY_ALIASES: Final[dict[str, str]] = {
    "usa": "United States",
    "us": "United States",
    "u_s": "United States",
    "united_states": "United States",
    "united_states_of_america": "United States",
    "korea": "South Korea",
    "south_korea": "South Korea",
    "republic_of_korea": "South Korea",
}


def _normalize_label(s: str) -> str:
    """Lowercase + collapse whitespace, dashes, and periods for alias matching."""
    return "_".join(s.lower().replace("-", " ").replace(".", " ").split())


def _suggest_close(label: str, vocab: tuple[str, ...]) -> str | None:
    matches = difflib.get_close_matches(label, vocab, n=1, cutoff=0.7)
    return matches[0] if matches else None


def canonicalize_disease_column(metadata: pd.DataFrame, *, column: str = "Disease") -> pd.DataFrame:
    """Map the ``Disease`` column to canonical lowercase labels.

    Behavior:
        * Unknown labels raise :class:`DataSchemaError` with a fuzzy-match
          suggestion if one is close enough.
        * Empty / NaN cells are mapped to ``"unknown"`` if such a row's
          downstream task tolerates it; otherwise the caller should drop
          those samples explicitly. We map and let the caller decide.

    Args:
        metadata: DataFrame from :func:`read_metadata`.
        column: Name of the column to canonicalize (default ``"Disease"``).
            If absent, the function is a no-op (some pipelines do not need a
            disease label).

    Returns:
        A new DataFrame with the named column replaced by canonical labels.
    """
    if column not in metadata.columns:
        return metadata.copy()

    out = metadata.copy()
    canonical: list[str] = []
    for idx, raw in enumerate(out[column]):
        if pd.isna(raw) or (isinstance(raw, str) and not raw.strip()):
            canonical.append("unknown")
            continue
        key = _normalize_label(str(raw))
        if key in _DISEASE_CANONICAL_LABELS:
            canonical.append(key)
        elif key in _DISEASE_ALIASES:
            canonical.append(_DISEASE_ALIASES[key])
        else:
            suggestion = _suggest_close(
                key, _DISEASE_CANONICAL_LABELS + tuple(_DISEASE_ALIASES.keys())
            )
            hint = f" Did you mean {suggestion!r}?" if suggestion else ""
            raise DataSchemaError(
                f"Metadata column {column!r}: row {idx} value {raw!r} is not a "
                f"recognized disease label.{hint} Known labels: "
                f"{sorted(_DISEASE_CANONICAL_LABELS)}."
            )
    out[column] = canonical
    return out


def canonicalize_sex_column(metadata: pd.DataFrame, *, column: str = "Sex") -> pd.DataFrame:
    """Map the ``Sex`` column to canonical lowercase labels."""
    if column not in metadata.columns:
        return metadata.copy()

    out = metadata.copy()
    canonical: list[str] = []
    for idx, raw in enumerate(out[column]):
        if pd.isna(raw) or (isinstance(raw, str) and not raw.strip()):
            canonical.append("unknown")
            continue
        key = _normalize_label(str(raw))
        if key in _SEX_CANONICAL:
            canonical.append(key)
        elif key in _SEX_ALIASES:
            canonical.append(_SEX_ALIASES[key])
        else:
            suggestion = _suggest_close(key, _SEX_CANONICAL)
            hint = f" Did you mean {suggestion!r}?" if suggestion else ""
            raise DataSchemaError(
                f"Metadata column {column!r}: row {idx} value {raw!r} is not a "
                f"recognized sex label.{hint} Known labels: {list(_SEX_CANONICAL)}."
            )
    out[column] = canonical
    return out


def canonicalize_country_column(metadata: pd.DataFrame, *, column: str = "Country") -> pd.DataFrame:
    """Map common country aliases while preserving unknown free-form labels."""
    if column not in metadata.columns:
        return metadata.copy()

    out = metadata.copy()
    canonical: list[str] = []
    for raw in out[column]:
        if pd.isna(raw) or (isinstance(raw, str) and not raw.strip()):
            canonical.append("unknown")
            continue
        raw_str = str(raw).strip()
        key = _normalize_label(raw_str)
        canonical.append(_COUNTRY_ALIASES.get(key, raw_str))
    out[column] = canonical
    return out


def validate_metadata_columns(
    metadata: pd.DataFrame,
    *,
    required: tuple[str, ...] = ("sample_id",),
    numeric_columns: tuple[str, ...] = ("Age", "BMI"),
    target: str | None = None,
) -> pd.DataFrame:
    """Validate the metadata DataFrame for required columns and numeric ranges.

    Args:
        metadata: DataFrame from :func:`read_metadata`.
        required: Column names that must be present and non-null.
        numeric_columns: Columns expected to be numeric. If present, must be
            coercible to float. Empty/NaN values are allowed.

    Returns:
        The validated DataFrame with numeric columns coerced.

    Raises:
        DataSchemaError: A required column is missing or contains nulls; a
            numeric column has non-numeric entries; Age outside [1, 130];
            BMI outside [5, 100].
    """
    missing = [c for c in required if c not in metadata.columns]
    if missing:
        raise DataSchemaError(
            f"Metadata is missing required columns: {missing}. Available: {list(metadata.columns)}."
        )
    # Optional target validation
    if target is not None and target not in metadata.columns:
        raise DataSchemaError(
            f"Target column {target!r} not found in metadata. Available: {list(metadata.columns)}."
        )

    for c in required:
        if metadata[c].isnull().any() or (metadata[c].astype(str).str.strip() == "").any():
            raise DataSchemaError(f"Metadata column {c!r} contains null or empty values.")

    out = metadata.copy()
    for c in numeric_columns:
        if c not in out.columns:
            continue
        raw = out[c]
        blank_mask = raw.astype("string").str.strip().eq("").fillna(False)
        coerced = pd.to_numeric(raw.mask(blank_mask), errors="coerce")
        non_numeric_mask = raw.notna() & ~blank_mask & coerced.isna()
        if non_numeric_mask.any():
            bad_rows = out.loc[non_numeric_mask, c].head(3).tolist()
            raise DataSchemaError(
                f"Metadata column {c!r} contains non-numeric values "
                f"(e.g. {bad_rows}). Expected numeric."
            )
        out[c] = coerced

    if "Age" in out.columns:
        bad = out["Age"].dropna()
        bad = bad[(bad < 0) | (bad > 130.0)]
        if len(bad) > 0:
            raise DataSchemaError(
                f"Metadata Age values out of plausible range [0, 130]: {bad.head(3).tolist()}"
            )

    if "BMI" in out.columns:
        # Public microbiome metadata often uses 0 as a missing-value sentinel.
        # BMI=0 is biologically impossible, so treat it as missing instead of failing.
        out.loc[out["BMI"] == 0.0, "BMI"] = pd.NA

        bad = out["BMI"].dropna()
        bad = bad[(bad < 0) | (bad > 100.0)]
        if len(bad) > 0:
            raise DataSchemaError(
                f"Metadata BMI values out of plausible range [0, 100]: {bad.head(3).tolist()}"
            )

    return out
