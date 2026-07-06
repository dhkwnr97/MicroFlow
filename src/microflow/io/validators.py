r"""Top-level orchestrator for ``microflow validate``.

Reads the abundance + metadata files, canonicalizes labels, checks that
sample IDs line up between the two, and produces a list of
:class:`microflow.concepts.QCStatus` verdicts (one per check). The CLI
prints the verdicts as a human-readable table.

This is the function the biologist hits with ``microflow validate``. It
must give actionable error messages - never a stack trace.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

import pandas as pd

from microflow.concepts.provenance import QCStatus

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    from pathlib import Path

    from microflow.concepts.tables import ASVTable, OTUTable

# ===================================================================

from microflow.errors import DataSchemaError, MicroFlowError
from microflow.io.metadata import (
    canonicalize_country_column,
    canonicalize_disease_column,
    canonicalize_sex_column,
    validate_metadata_columns,
)
from microflow.io.readers import read_abundance, read_metadata

__all__ = [
    "ValidationReport",
    "validate",
]


class ValidationReport:
    r"""Result of :func:`validate`.

    Attributes:
        ok: True if every check is ``pass`` or ``warn``; False if any check
            is ``fail``.
        verdicts: One ``QCStatus`` per check, in execution order.
        abundance: The validated abundance concept (only if all blocking
            checks passed; otherwise None).
        metadata: The validated metadata DataFrame (only if loadable;
            otherwise None).
    """

    def __init__(
        self,
        *,
        verdicts: list[QCStatus],
        abundance: OTUTable | ASVTable | None,
        metadata: object | None,
    ) -> None:
        self.verdicts = verdicts
        self.abundance = abundance
        self.metadata = metadata

    @property
    def ok(self) -> bool:
        return not any(v.status == "fail" for v in self.verdicts)

    def summary(self) -> str:
        rows = [f"  [{v.status.upper():4s}] {v.step}: {v.message}" for v in self.verdicts]
        header = "validation OK" if self.ok else "validation FAILED"
        return f"{header}\n" + "\n".join(rows) + "\n"


def _now() -> datetime:
    return datetime.now(tz=UTC)


def _missing_like_mask(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip().str.lower()
    text_missing = text.isin(["", "unknown"]).fillna(False)
    return series.isna() | text_missing


def _metadata_missingness_verdict(metadata: pd.DataFrame) -> QCStatus:
    tracked = ("Age", "BMI", "Sex", "Country")
    metrics: dict[str, float] = {}
    parts: list[str] = []
    for column in tracked:
        if column not in metadata.columns:
            continue
        fraction = float(_missing_like_mask(metadata[column]).mean())
        metrics[f"missing_fraction_{column}"] = fraction
        parts.append(f"{column}={fraction:.3f}")

    if not metrics:
        return QCStatus(
            step="metadata_missingness",
            status="pass",
            metrics={},
            message="No optional metadata columns tracked for missingness were present.",
            timestamp=_now(),
        )

    status = "warn" if any(value > 0.0 for value in metrics.values()) else "pass"
    return QCStatus(
        step="metadata_missingness",
        status=status,
        metrics=metrics,
        message="Metadata missingness: " + ", ".join(parts) + ".",
        timestamp=_now(),
    )


def _target_readiness_verdict(
    *,
    metadata: pd.DataFrame,
    overlap_ids: set[str],
    target_column: str,
) -> QCStatus | None:
    if target_column not in metadata.columns:
        return QCStatus(
            step="target_label_readiness",
            status="fail",
            metrics={},
            message=(
                f"Target column {target_column!r} is not present in metadata. "
                f"Available: {list(metadata.columns)}."
            ),
            timestamp=_now(),
        )

    if not overlap_ids:
        return None

    target_meta = metadata[metadata["sample_id"].isin(overlap_ids)].copy()
    missing_mask = _missing_like_mask(target_meta[target_column])
    if missing_mask.any():
        bad_ids = target_meta.loc[missing_mask, "sample_id"].head(5).tolist()
        return QCStatus(
            step="target_label_readiness",
            status="fail",
            metrics={"n_missing_or_unknown": float(missing_mask.sum())},
            message=(
                f"Target column {target_column!r} has missing/blank/'unknown' "
                f"labels among overlapping samples (e.g. {bad_ids})."
            ),
            timestamp=_now(),
        )

    labels = target_meta[target_column].astype(str).str.strip()
    classes = tuple(sorted(set(labels.tolist())))
    if len(classes) < 2:
        return QCStatus(
            step="target_label_readiness",
            status="fail",
            metrics={"n_classes": float(len(classes))},
            message=(
                f"Target column {target_column!r} has < 2 usable classes "
                f"among overlapping samples ({classes})."
            ),
            timestamp=_now(),
        )

    return QCStatus(
        step="target_label_readiness",
        status="pass",
        metrics={
            "n_labeled": float(len(labels)),
            "n_classes": float(len(classes)),
        },
        message=(
            f"Target column {target_column!r} is classification-ready across "
            f"{len(labels)} overlapping samples and {len(classes)} classes."
        ),
        timestamp=_now(),
    )


def validate(
    *,
    abundance_path: str | Path,
    metadata_path: str | Path,
    feature_kind: Literal["OTU", "ASV"] = "OTU",
    layout: Literal["wide", "long", "auto"] = "auto",
    sample_id_column: str = "sample_id",
    target_column: str | None = None,
) -> ValidationReport:
    r"""Run the full validation pipeline on biologist-supplied inputs.

    The pipeline:
        1. Read the abundance file (wide -> long melt happens here).
        2. Read the metadata file.
        3. Validate required metadata columns + canonicalize Disease / Sex / Country.
        4. Cross-check sample IDs between abundance and metadata.
        5. If requested, check target labels on overlapping samples.
        6. Emit a QC verdict for each step.

    The function never raises - all errors are captured as ``fail`` QC
    verdicts so the CLI can render them in a stable form.

    Args:
        abundance_path: Path to the abundance CSV/TSV.
        metadata_path: Path to the metadata CSV/TSV.
        feature_kind: OTU or ASV (drives which concept is produced).
        layout: ``"wide"``, ``"long"``, or ``"auto"`` (default).
        sample_id_column: Name of the sample-ID column in the input files.
        target_column: Optional classification target column to audit for
            missing/blank/``"unknown"`` labels among overlapping samples.

    Returns:
        A :class:`ValidationReport`.
    """
    verdicts: list[QCStatus] = []
    abundance: OTUTable | ASVTable | None = None
    metadata = None

    # Step 1: abundance.
    try:
        abundance = read_abundance(
            abundance_path,
            layout=layout,
            feature_kind=feature_kind,
            sample_id_column=sample_id_column,
        )
        verdicts.append(
            QCStatus(
                step="read_abundance",
                status="pass",
                metrics={
                    "n_samples": float(abundance.n_samples),
                    "n_features": float(abundance.n_features),
                },
                message=(
                    f"Loaded {abundance.n_samples} samples x {abundance.n_features} features."
                ),
                timestamp=_now(),
            )
        )
    except (DataSchemaError, MicroFlowError, FileNotFoundError) as exc:
        verdicts.append(
            QCStatus(
                step="read_abundance",
                status="fail",
                metrics={},
                message=str(exc),
                timestamp=_now(),
            )
        )

    # Step 2: metadata.
    try:
        metadata_raw = read_metadata(metadata_path, sample_id_column=sample_id_column)
        metadata_validated = validate_metadata_columns(metadata_raw)
        metadata_validated = canonicalize_disease_column(metadata_validated)
        metadata_validated = canonicalize_sex_column(metadata_validated)
        metadata_validated = canonicalize_country_column(metadata_validated)
        metadata = metadata_validated
        verdicts.append(
            QCStatus(
                step="read_metadata",
                status="pass",
                metrics={"n_samples": float(len(metadata_validated))},
                message=(
                    f"Loaded {len(metadata_validated)} sample rows with "
                    f"columns {list(metadata_validated.columns)}."
                ),
                timestamp=_now(),
            )
        )
        verdicts.append(_metadata_missingness_verdict(metadata_validated))
    except (DataSchemaError, MicroFlowError, FileNotFoundError) as exc:
        verdicts.append(
            QCStatus(
                step="read_metadata",
                status="fail",
                metrics={},
                message=str(exc),
                timestamp=_now(),
            )
        )

    # Step 3: sample-ID overlap and target readiness.
    if abundance is not None and metadata is not None:
        abundance_ids = set(abundance.sample_ids)
        metadata_ids = set(metadata["sample_id"].tolist())
        only_in_abundance = abundance_ids - metadata_ids
        only_in_metadata = metadata_ids - abundance_ids
        intersection = abundance_ids & metadata_ids
        if not intersection:
            verdicts.append(
                QCStatus(
                    step="sample_id_overlap",
                    status="fail",
                    metrics={"n_overlap": 0.0},
                    message=(
                        "Abundance and metadata files share zero sample IDs. "
                        "Check that the sample_id column matches between the two files."
                    ),
                    timestamp=_now(),
                )
            )
        elif only_in_abundance or only_in_metadata:
            verdicts.append(
                QCStatus(
                    step="sample_id_overlap",
                    status="warn",
                    metrics={
                        "n_overlap": float(len(intersection)),
                        "n_only_abundance": float(len(only_in_abundance)),
                        "n_only_metadata": float(len(only_in_metadata)),
                    },
                    message=(
                        f"{len(intersection)} samples overlap; "
                        f"{len(only_in_abundance)} only in abundance, "
                        f"{len(only_in_metadata)} only in metadata. "
                        "Non-overlapping samples will be silently dropped downstream."
                    ),
                    timestamp=_now(),
                )
            )
        else:
            verdicts.append(
                QCStatus(
                    step="sample_id_overlap",
                    status="pass",
                    metrics={"n_overlap": float(len(intersection))},
                    message=f"All {len(intersection)} sample IDs overlap.",
                    timestamp=_now(),
                )
            )

        if target_column is not None:
            target_verdict = _target_readiness_verdict(
                metadata=metadata,
                overlap_ids=intersection,
                target_column=target_column,
            )
            if target_verdict is not None:
                verdicts.append(target_verdict)

    return ValidationReport(verdicts=verdicts, abundance=abundance, metadata=metadata)
