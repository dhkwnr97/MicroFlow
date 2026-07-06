r"""`microflow validate` - schema-check user inputs and report verdicts."""

from __future__ import annotations

from pathlib import Path

import typer

from microflow.io.validators import validate

__all__ = ["validate_cmd"]


def validate_cmd(
    abundance: Path = typer.Option(..., "--abundance", "-a", help="Abundance CSV/TSV."),
    metadata: Path = typer.Option(..., "--metadata", "-m", help="Metadata CSV/TSV."),
    feature_kind: str = typer.Option(
        "OTU",
        "--feature-kind",
        help="Kind of feature: OTU or ASV.",
    ),
    layout: str = typer.Option(
        "auto",
        "--layout",
        help="Abundance layout: wide | long | auto.",
    ),
    sample_id_column: str = typer.Option(
        "sample_id",
        "--sample-id-column",
        help="Sample-ID column name.",
    ),
) -> None:
    r"""Validate inputs and print a per-step verdict summary."""
    if feature_kind not in {"OTU", "ASV"}:
        typer.secho(
            f"--feature-kind must be OTU or ASV (got {feature_kind!r}).",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)
    if layout not in {"wide", "long", "auto"}:
        typer.secho(
            f"--layout must be wide | long | auto (got {layout!r}).",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)

    report = validate(
        abundance_path=abundance,
        metadata_path=metadata,
        feature_kind=feature_kind,  # type: ignore[arg-type]
        layout=layout,  # type: ignore[arg-type]
        sample_id_column=sample_id_column,
        target_column=None,
    )
    for verdict in report.verdicts:
        color = {
            "pass": typer.colors.GREEN,
            "warn": typer.colors.YELLOW,
            "fail": typer.colors.RED,
        }[verdict.status]
        typer.secho(
            f"  [{verdict.status.upper():4s}] {verdict.step}: {verdict.message}",
            fg=color,
        )
    if report.ok:
        typer.secho("\nvalidation OK", fg=typer.colors.GREEN, bold=True)
    else:
        typer.secho("\nvalidation FAILED", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)
