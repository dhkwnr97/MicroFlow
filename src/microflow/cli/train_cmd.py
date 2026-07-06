"""`microflow train` - fit a LightGBM classifier on user data and persist it.

The simple training path (LightGBM + conformal) is always available; the
Riemannian flow-matching training path is engaged via ``--use-rfm`` once
Phase 4 manifold validation is complete (per the plan file). This module
ships the LightGBM path now.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

from microflow.downstream.baseline import fit_lightgbm
from microflow.downstream.conformal import calibrate_split_conformal
from microflow.io.normalize import counts_to_clr
from microflow.io.validators import validate

__all__ = ["train_cmd"]


def train_cmd(
    abundance: Path = typer.Option(..., "--abundance", "-a"),
    metadata: Path = typer.Option(..., "--metadata", "-m"),
    target: str = typer.Option(..., "--target", "-t"),
    output_dir: Path = typer.Option(Path("checkpoints"), "--output-dir", "-o"),
    feature_kind: str = typer.Option("OTU", "--feature-kind"),
    layout: str = typer.Option("auto", "--layout"),
    alpha: float = typer.Option(0.1, "--alpha"),
    pseudocount: float = typer.Option(0.5, "--pseudocount"),
    seed: int = typer.Option(20260514, "--seed"),
) -> None:
    """Train the baseline classifier and store the artifacts under ``output_dir``."""
    typer.echo("Validating inputs ...")
    rep = validate(
        abundance_path=abundance,
        metadata_path=metadata,
        feature_kind=feature_kind,  # type: ignore[arg-type]
        layout=layout,  # type: ignore[arg-type]
        target_column=target,
    )
    if not rep.ok or rep.abundance is None or rep.metadata is None:
        typer.secho("validation FAILED.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    if target not in rep.metadata.columns:
        typer.secho(
            f"Target {target!r} not in metadata. Available: {list(rep.metadata.columns)}",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)

    typer.echo("CLR transform ...")
    clr = counts_to_clr(rep.abundance, pseudocount=pseudocount)
    X = clr.to_wide()
    meta = rep.metadata.set_index("sample_id")
    common = [s for s in X.index if s in meta.index]
    X = X.loc[common]
    y_labels = meta.loc[common, target].astype(str).to_numpy()
    classes = tuple(sorted(set(y_labels.tolist())))
    if len(classes) < 2:
        typer.secho(f"Target has < 2 classes ({classes}).", fg=typer.colors.RED)
        raise typer.Exit(code=2)
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = np.array([label_to_idx[v] for v in y_labels], dtype=np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_int))
    n_cal = (
        max(int(round(0.2 * len(perm))), 100)
        if len(perm) >= 500
        else max(1, int(round(0.2 * len(perm))))
    )
    cal_global = perm[:n_cal]
    train_global = perm[n_cal:]

    typer.echo(f"Fit LightGBM on {len(train_global)} samples, calibrate on {len(cal_global)} ...")
    model = fit_lightgbm(X.iloc[train_global], y_int[train_global], class_labels=classes)
    calibration = calibrate_split_conformal(
        model=model, X_cal=X.iloc[cal_global], y_cal=y_int[cal_global], alpha=alpha
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "lightgbm.txt"
    model.booster_.save_model(str(model_path))

    metadata_path = output_dir / "calibration.json"
    metadata_path.write_text(
        json.dumps(
            {
                "alpha": calibration.alpha,
                "quantile": calibration.quantile,
                "n_calibration": calibration.n_calibration,
                "class_labels": list(calibration.class_labels),
                "coverage_interpretation": calibration.coverage_interpretation,
                "feature_ids": list(X.columns),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    typer.secho(
        f"Wrote model -> {model_path} and calibration -> {metadata_path}.",
        fg=typer.colors.GREEN,
    )
