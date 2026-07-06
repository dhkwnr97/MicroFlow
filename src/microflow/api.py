"""Python API mirroring the CLI.

Most Python users will call these functions rather than spawning the CLI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from microflow.io.validators import ValidationReport
from microflow.io.validators import validate as _validate

__all__ = [
    "ValidationReport",
    "analyze",
    "validate",
]


def validate(
    *,
    abundance: str | Path,
    metadata: str | Path,
    feature_kind: Literal["OTU", "ASV"] = "OTU",
    layout: Literal["wide", "long", "auto"] = "auto",
    sample_id_column: str = "sample_id",
    target_column: str | None = None,
) -> ValidationReport:
    """Validate user inputs. See :func:`microflow.io.validators.validate`."""
    return _validate(
        abundance_path=abundance,
        metadata_path=metadata,
        feature_kind=feature_kind,
        layout=layout,
        sample_id_column=sample_id_column,
        target_column=target_column,
    )


def analyze(
    *,
    abundance: str | Path,
    metadata: str | Path,
    target: str,
    output: str | Path = "report.pdf",
    feature_kind: Literal["OTU", "ASV"] = "OTU",
    layout: Literal["wide", "long", "auto"] = "auto",
    alpha: float = 0.1,
    use_analyst: bool = True,
    analyst_provider: Literal["anthropic", "openai", "gemini"] = "anthropic",
    pseudocount: float = 0.5,
    seed: int = 20260514,
) -> Path:
    """Run the full analysis pipeline programmatically.

    Returns the path to the generated PDF report.

    See :func:`microflow.cli.analyze_cmd.analyze_cmd` for parameter semantics.
    """
    from microflow.cli.analyze_cmd import analyze_cmd as _analyze_cmd

    # Invoke the CLI command function directly. Typer parameter defaults are
    # not honored when calling as a plain function, so we pass them explicitly.
    _analyze_cmd(
        abundance=Path(abundance),
        metadata=Path(metadata),
        target=target,
        output=Path(output),
        feature_kind=feature_kind,
        layout=layout,
        sample_id_column="sample_id",
        test_fraction=0.30,
        alpha=alpha,
        seed=seed,
        use_analyst=use_analyst,
        analyst_provider=analyst_provider,
        pseudocount=pseudocount,
    )
    return Path(output)
