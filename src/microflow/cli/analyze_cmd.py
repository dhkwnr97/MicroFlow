r"""`microflow analyze` - the end-to-end biologist-facing pipeline.

Pipeline (LightGBM-baseline path, always-on):

1. Validate inputs (:mod:`microflow.io.validators`).
2. CLR transform (:func:`microflow.io.normalize.counts_to_clr`).
3. Split-train-cal-test, fit LightGBM, calibrate split-conformal,
   predict on test.
4. SHAP attributions on the top samples.
5. Optionally run the Analyst (if an API key is configured).
6. Render PDF + HTML report.

The "research path" (Riemannian flow matching + downstream HGT) is
engaged via ``--use-hgt`` once Phase 4 + 6 are end-to-end validated.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import typer

from microflow.concepts.prediction import Prediction
from microflow.config import load_config
from microflow.config.secrets import get_api_key, load_dotenv_if_present
from microflow.downstream.baseline import fit_lightgbm_auto, predict_proba_lightgbm
from microflow.downstream.conformal import (
    calibrate_split_conformal,
    empirical_coverage,
    predict_conformal_sets,
)
from microflow.downstream.shap import compute_shap_attribution
from microflow.io.normalize import counts_to_clr
from microflow.io.validators import validate
from microflow.reporting.assemble import assemble_report_data
from microflow.reporting.html import render_html_report
from microflow.reporting.pdf import render_pdf_report

__all__ = ["analyze_cmd"]


_DEFAULT_TEST_FRACTION = 0.30
_DEFAULT_CAL_FRACTION = 0.50  # of the post-test remainder.
_DEFAULT_ALPHA = 0.1
_DEFAULT_SEED = 20260514


def _make_lightgbm_safe_feature_names(columns: object) -> list[str]:
    r"""Make feature names safe for LightGBM while preserving column order.

    LightGBM rejects feature names containing JSON-special characters such as
    [, ], {, }, ", and :. Microbiome taxonomy strings often contain these
    characters, so the CLI sanitizes feature names once immediately after CLR
    wide-table construction.

    The transformation is deterministic and uniqueness-preserving.
    """
    safe_names: list[str] = []
    seen: dict[str, int] = {}

    for i, col in enumerate(columns):
        name = str(col)

        # Characters rejected by LightGBM's JSON feature-name handling.
        name = re.sub(r'[\[\]\{\}":]', "_", name)

        # Keep the name compact and shell/report friendly.
        name = re.sub(r"\s+", "_", name)
        name = re.sub(r"_+", "_", name).strip("_")

        if not name:
            name = f"feature_{i}"

        # Preserve uniqueness after sanitization.
        count = seen.get(name, 0)
        seen[name] = count + 1
        if count > 0:
            name = f"{name}__dup{count}"

        safe_names.append(name)

    return safe_names


def analyze_cmd(
    abundance: Path = typer.Option(..., "--abundance", "-a"),
    metadata: Path = typer.Option(..., "--metadata", "-m"),
    target: str = typer.Option(..., "--target", "-t", help="Metadata column to predict."),
    output: Path = typer.Option(Path("report.pdf"), "--output", "-o", help="PDF path."),
    feature_kind: str = typer.Option("OTU", "--feature-kind"),
    layout: str = typer.Option("auto", "--layout"),
    sample_id_column: str = typer.Option("sample_id", "--sample-id-column"),
    test_fraction: float = typer.Option(_DEFAULT_TEST_FRACTION, "--test-fraction"),
    alpha: float = typer.Option(_DEFAULT_ALPHA, "--alpha"),
    seed: int = typer.Option(_DEFAULT_SEED, "--seed"),
    use_analyst: bool = typer.Option(True, "--analyst/--no-analyst"),
    analyst_provider: str = typer.Option(
        "auto",
        "--analyst-provider",
        help="'auto' (pick based on which API key is in .env), or 'anthropic'/'openai'/'gemini', "
        "or a full pydantic_ai model string like 'openai:gpt-4o-mini'.",
    ),
    pseudocount: float = typer.Option(0.5, "--pseudocount"),
    autotune: bool = typer.Option(
        True,
        "--autotune/--no-autotune",
        help="Use FLAML to auto-tune LightGBM hyperparameters within --tune-seconds. "
        "Default ON because biologists are not tuning experts.",
    ),
    tune_seconds: int = typer.Option(
        600,
        "--tune-seconds",
        min=5,
        help=(
            "FLAML wall-clock budget when --autotune is on. v5 default 600s "
            "(10 minutes per outer fold). Set lower for a coffee-break run."
        ),
    ),
    tune_metric: str = typer.Option(
        "ap",
        "--tune-metric",
        help=(
            "FLAML metric: ap (default; AUPRC under class imbalance per v5), "
            "log_loss, roc_auc, accuracy, f1."
        ),
    ),
) -> None:
    """Run the end-to-end analysis pipeline."""
    typer.secho("== MicroFlow analyze ==", bold=True)
    # Load .env so the Analyst can pick up provider keys without extra setup.
    load_dotenv_if_present()
    _ = load_config()  # validates config-side defaults are well-formed.

    typer.echo(f"1/6 validating inputs ({abundance}, {metadata}) ...")
    report = validate(
        abundance_path=abundance,
        metadata_path=metadata,
        feature_kind=feature_kind,  # type: ignore[arg-type]
        layout=layout,  # type: ignore[arg-type]
        sample_id_column=sample_id_column,
        target_column=target,
    )
    if not report.ok:
        typer.secho(
            "validation FAILED. Run `microflow validate` to see verdicts.", fg=typer.colors.RED
        )
        raise typer.Exit(code=1)
    if report.abundance is None or report.metadata is None:
        raise typer.Exit(code=1)

    if target not in report.metadata.columns:
        typer.secho(
            f"Target column {target!r} is not present in metadata.csv. "
            f"Available: {list(report.metadata.columns)}",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)

    typer.echo("2/6 CLR transform ...")
    clr = counts_to_clr(report.abundance, pseudocount=pseudocount)
    X = clr.to_wide()  # samples x features

    # LightGBM cannot accept feature names containing JSON-special characters.
    # Sanitize once here so every downstream stage receives the same columns.
    original_feature_names = tuple(str(c) for c in X.columns)
    safe_feature_names = _make_lightgbm_safe_feature_names(X.columns)
    X = X.copy()
    X.columns = safe_feature_names
    X.attrs["microflow_original_feature_names"] = original_feature_names
    X.attrs["microflow_safe_feature_names"] = tuple(safe_feature_names)

    # Align metadata with abundance sample order.
    meta = report.metadata.set_index("sample_id")
    common = [s for s in X.index if s in meta.index]
    X = X.loc[common]
    y_labels = meta.loc[common, target].astype(str).to_numpy()

    classes = tuple(sorted(set(y_labels.tolist())))
    if len(classes) < 2:
        typer.secho(
            f"Target column {target!r} has < 2 classes ({classes}). Need at least 2 to classify.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)

    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = np.array([label_to_idx[v] for v in y_labels], dtype=np.int64)

    if autotune:
        typer.echo(
            f"3/6 fit baseline LightGBM (auto-tune {tune_seconds}s, metric={tune_metric}) ..."
        )
    else:
        typer.echo("3/6 fit baseline LightGBM (fixed hyperparameters) ...")
    # Random train / cal / test split. The stratified-split helper is
    # available for callers that want it; this CLI path uses a single
    # random permutation to keep the dependency chain shallow.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_int))
    n_test = max(1, int(round(test_fraction * len(perm))))
    test_global = perm[:n_test]
    rest = perm[n_test:]
    n_cal = max(1, int(round(_DEFAULT_CAL_FRACTION * len(rest))))
    cal_global = rest[:n_cal]
    train_global = rest[n_cal:]

    X_train = X.iloc[train_global]
    X_cal = X.iloc[cal_global]
    X_test = X.iloc[test_global]
    y_train = y_int[train_global]
    y_cal = y_int[cal_global]
    y_test = y_int[test_global]

    model = fit_lightgbm_auto(
        X_train,
        y_train,
        class_labels=classes,
        autotune=autotune,
        time_budget_seconds=tune_seconds,
        metric=tune_metric,
        seed=seed,
    )

    typer.echo("4/6 calibrate conformal predictor ...")
    calibration = calibrate_split_conformal(model=model, X_cal=X_cal, y_cal=y_cal, alpha=alpha)
    proba, _ = predict_proba_lightgbm(model, X_test)
    predicted_classes = [classes[i] for i in proba.argmax(axis=1)]

    predictions = [
        Prediction(
            sample_id=str(X_test.index[i]),
            class_labels=classes,
            probabilities=tuple(float(p) for p in proba[i]),
            predicted_class=predicted_classes[i],
        )
        for i in range(len(X_test))
    ]
    conformal_sets = predict_conformal_sets(
        model=model,
        calibration=calibration,
        X_test=X_test,
        sample_ids=[str(s) for s in X_test.index],
    )
    coverage = empirical_coverage(
        prediction_sets=conformal_sets,
        y_true=[classes[i] for i in y_test],
    )

    typer.echo("5/6 SHAP attributions ...")
    top_samples = X_test.head(min(6, len(X_test)))
    shap_explanations = compute_shap_attribution(
        model=model,
        X=top_samples,
        model_target="lightgbm_classifier",
        sample_ids=[str(s) for s in top_samples.index],
    )

    typer.echo("6/6 render report ...")
    analyst_output = None
    if use_analyst:
        try:
            analyst_output = _maybe_run_analyst(
                shap_explanations=shap_explanations,
                classes=classes,
                conformal_sets=conformal_sets,
                coverage=coverage,
                provider_name=analyst_provider,
                cohort_summary=f"{len(common)} samples from a user-supplied cohort.",
            )
        except Exception as exc:
            typer.secho(
                f"Analyst step failed (continuing without narrative): {exc}",
                fg=typer.colors.YELLOW,
            )

    report_data = assemble_report_data(
        title=f"MicroFlow analysis report - target={target}",
        predictions=predictions,
        conformal_sets=conformal_sets,
        shap_explanations=shap_explanations,
        qc_verdicts=tuple(report.verdicts),
        analyst_output=analyst_output,
        target_alpha=alpha,
    )

    html_path = output.with_suffix(".html")
    render_html_report(report_data, output_path=html_path)
    render_pdf_report(report_data, output_path=output)

    typer.secho(f"Report written to {output} (and {html_path}).", fg=typer.colors.GREEN, bold=True)
    typer.echo(
        f"  test-set coverage at alpha={alpha:.2f}: {coverage:.3f} "
        f"(target: 1 - alpha = {1.0 - alpha:.2f})"
    )


def _maybe_run_analyst(
    *,
    shap_explanations: list,
    classes: tuple[str, ...],
    conformal_sets: list,
    coverage: float,
    provider_name: str,
    cohort_summary: str,
) -> object | None:
    """Run the Analyst if an API key is available; return None on missing key."""
    # Resolve provider name -> concrete provider via the pydantic_ai wrapper.
    # When `provider_name == "auto"`, the wrapper picks based on whichever
    # API key was loaded by python-dotenv.
    from microflow.analyst.provider import get_provider, select_default_provider
    from microflow.analyst.runner import run_analyst

    # Give the user a friendly bailout when no key is set.
    if provider_name.lower() == "auto":
        chosen = select_default_provider()
        if chosen is None:
            typer.secho(
                "No LLM API key found in .env or environment; skipping Analyst narrative. "
                "Run `microflow config set-key <anthropic|openai|gemini>` to enable.",
                fg=typer.colors.YELLOW,
            )
            return None
    else:
        # For an explicit provider name, only check that *its* key is present.
        # We still let get_provider() raise if the user gave a bogus name.
        if get_api_key(provider_name.split(":", 1)[0]) is None:
            typer.secho(
                f"No API key stored for {provider_name}; skipping Analyst narrative. "
                f"Run `microflow config set-key {provider_name.split(':', 1)[0]}` to enable.",
                fg=typer.colors.YELLOW,
            )
            return None

    provider = get_provider(provider_name)

    # Take the top-ranked features by absolute SHAP averaged across samples.
    if not shap_explanations:
        return None
    feature_names = shap_explanations[0].feature_ids
    abs_avg = sum(abs(np.asarray(e.shap_values)) for e in shap_explanations) / len(
        shap_explanations
    )
    order = np.argsort(-abs_avg)[:10]
    top_features = [
        {
            "feature_id": feature_names[i],
            "feature_name": feature_names[i],
            "shap_value": float(shap_explanations[0].shap_values[i]),
            "shap_abs_rank": int(rank),
        }
        for rank, i in enumerate(order, start=1)
    ]
    pos_label = classes[-1]
    neg_label = classes[0]
    abstention_rate = sum(1 for cs in conformal_sets if cs.set_size != 1) / max(
        len(conformal_sets), 1
    )
    return run_analyst(
        provider=provider,
        top_features=top_features,
        target_label_positive=pos_label,
        target_label_negative=neg_label,
        cohort_summary=cohort_summary,
        conformal_coverage_kind="marginal",
        empirical_coverage=float(coverage),
        abstention_rate=float(abstention_rate),
        n_samples=len(conformal_sets),
        cohort_population_summary="Cohort population strata unspecified.",
    )
