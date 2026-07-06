"""LangGraph node callables.

Each node is a plain function ``state -> updated_state``. Keeping nodes
as functions (not classes) means the LangGraph graph is just a wiring
declaration on top - the actual logic mirrors the imperative
``microflow analyze`` command in ``cli/analyze_cmd.py``.

The state object (:class:`AnalyzeState`) collects every artifact the
downstream nodes need; it is intentionally permissive (``total=False``)
because the graph can be partially executed (e.g., during smoke tests).

Wired stages:
    ReadAbundanceNode   - read CSV/TSV, build typed concepts.
    QCValidateNode      - run microflow.io.validators.validate.
    ManifoldEmbedNode   - CLR transform (baseline 'embedding' path).
    PredictShapNode     - LightGBM + split-conformal + SHAP top-k.
    AnalystNode         - LLM-as-Analyst three-step (skipped if no key).
    ReportNode          - HTML + PDF render.
"""

from __future__ import annotations

from typing import Any, TypedDict

__all__ = [
    "AnalystNode",
    "AnalyzeState",
    "ManifoldEmbedNode",
    "PredictShapNode",
    "QCValidateNode",
    "ReadAbundanceNode",
    "ReportNode",
]


class AnalyzeState(TypedDict, total=False):
    """Shared state object passed between LangGraph nodes."""

    # Inputs:
    abundance_path: str
    metadata_path: str
    target: str
    output_path: str
    alpha: float
    seed: int
    pseudocount: float
    analyst_provider_name: str  # 'auto' / 'anthropic' / 'openai' / 'gemini'

    # Derived artifacts:
    abundance: Any
    metadata: Any
    qc_verdicts: Any
    clr: Any
    classes: Any
    predictions: Any
    conformal_sets: Any
    coverage: float
    shap_explanations: Any
    analyst_output: Any
    report_data: Any
    report_path: str


# ---------------------------------------------------------------------------
# 1. Read abundance + metadata
# ---------------------------------------------------------------------------
def ReadAbundanceNode(state: AnalyzeState) -> AnalyzeState:  # noqa: N802 - LangGraph node name.
    """Read the abundance + metadata files into typed concepts."""
    from microflow.io.readers import read_abundance, read_metadata

    abundance = read_abundance(state["abundance_path"])
    metadata = read_metadata(state["metadata_path"])
    return {**state, "abundance": abundance, "metadata": metadata}


# ---------------------------------------------------------------------------
# 2. QC validate (does NOT raise on failure - records verdicts)
# ---------------------------------------------------------------------------
def QCValidateNode(state: AnalyzeState) -> AnalyzeState:  # noqa: N802
    """Run validators and stash QC verdicts on the state."""
    from microflow.io.validators import validate

    report = validate(
        abundance_path=state["abundance_path"],
        metadata_path=state["metadata_path"],
    )
    return {**state, "qc_verdicts": report.verdicts}


# ---------------------------------------------------------------------------
# 3. Manifold embed (CLR baseline path)
# ---------------------------------------------------------------------------
def ManifoldEmbedNode(state: AnalyzeState) -> AnalyzeState:  # noqa: N802
    """CLR transform (the always-on baseline 'embedding')."""
    from microflow.io.normalize import counts_to_clr

    pseudocount = float(state.get("pseudocount", 0.5))
    clr = counts_to_clr(state["abundance"], pseudocount=pseudocount)
    return {**state, "clr": clr}


# ---------------------------------------------------------------------------
# 4. Predict + SHAP (LightGBM baseline + split-conformal + SHAP)
# ---------------------------------------------------------------------------
def PredictShapNode(state: AnalyzeState) -> AnalyzeState:  # noqa: N802
    """Train LightGBM, calibrate split-conformal, run SHAP on top samples.

    Implementation mirrors :func:`microflow.cli.analyze_cmd.analyze_cmd`
    but produces no console output - the state dict is the channel.
    """
    import numpy as np

    from microflow.concepts.prediction import Prediction
    from microflow.downstream.baseline import (
        fit_lightgbm_auto,
        predict_proba_lightgbm,
    )
    from microflow.downstream.conformal import (
        calibrate_split_conformal,
        empirical_coverage,
        predict_conformal_sets,
    )
    from microflow.downstream.shap import compute_shap_attribution

    target = state["target"]
    seed = int(state.get("seed", 20_260_514))
    alpha = float(state.get("alpha", 0.1))
    test_fraction = 0.30
    cal_fraction_of_rest = 0.50

    clr = state["clr"]
    metadata = state["metadata"]
    if target not in metadata.columns:
        raise ValueError(
            f"target column {target!r} missing from metadata; available: {list(metadata.columns)}"
        )

    X = clr.to_wide()
    meta_indexed = metadata.set_index("sample_id")
    common = [s for s in X.index if s in meta_indexed.index]
    X = X.loc[common]
    y_labels = meta_indexed.loc[common, target].astype(str).to_numpy()
    classes = tuple(sorted(set(y_labels.tolist())))
    if len(classes) < 2:
        raise ValueError(
            f"target {target!r} has fewer than 2 classes after sample-id alignment ({classes})."
        )
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = np.array([label_to_idx[v] for v in y_labels], dtype=np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_int))
    n_test = max(1, int(round(test_fraction * len(perm))))
    test_global = perm[:n_test]
    rest = perm[n_test:]
    n_cal = max(1, int(round(cal_fraction_of_rest * len(rest))))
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
        autotune=False,
        time_budget_seconds=5,
        metric="ap",
        seed=seed,
    )
    calibration = calibrate_split_conformal(
        model=model,
        X_cal=X_cal,
        y_cal=y_cal,
        alpha=alpha,
    )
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
    top_k = min(6, len(X_test))
    top_samples = X_test.head(top_k)
    shap_explanations = compute_shap_attribution(
        model=model,
        X=top_samples,
        model_target="lightgbm_classifier",
        sample_ids=[str(s) for s in top_samples.index],
    )

    return {
        **state,
        "classes": classes,
        "predictions": predictions,
        "conformal_sets": conformal_sets,
        "coverage": float(coverage),
        "shap_explanations": shap_explanations,
    }


# ---------------------------------------------------------------------------
# 5. Analyst (LLM-as-Analyst three-step). Skipped silently if no key.
# ---------------------------------------------------------------------------
def AnalystNode(state: AnalyzeState) -> AnalyzeState:  # noqa: N802
    """Run the LLM-as-Analyst; returns analyst_output=None if no API key."""
    import numpy as np

    from microflow.analyst.provider import (
        get_provider,
        select_default_provider,
    )
    from microflow.analyst.runner import run_analyst
    from microflow.config.secrets import get_api_key

    provider_name = state.get("analyst_provider_name", "auto")
    if provider_name == "auto":
        chosen = select_default_provider()
        if chosen is None:
            return {**state, "analyst_output": None}
    else:
        if get_api_key(provider_name.split(":", 1)[0]) is None:
            return {**state, "analyst_output": None}

    shap_explanations = state.get("shap_explanations") or []
    if not shap_explanations:
        return {**state, "analyst_output": None}

    classes = state["classes"]
    conformal_sets = state["conformal_sets"]
    coverage = float(state.get("coverage", 0.0))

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

    provider = get_provider(provider_name)
    analyst_output = run_analyst(
        provider=provider,
        top_features=top_features,
        target_label_positive=pos_label,
        target_label_negative=neg_label,
        cohort_summary=f"{len(state.get('predictions') or [])} test-set predictions.",
        conformal_coverage_kind="marginal",
        empirical_coverage=coverage,
        abstention_rate=float(abstention_rate),
        n_samples=len(conformal_sets),
        cohort_population_summary="Cohort population strata unspecified.",
    )
    return {**state, "analyst_output": analyst_output}


# ---------------------------------------------------------------------------
# 6. Report (HTML + PDF)
# ---------------------------------------------------------------------------
def ReportNode(state: AnalyzeState) -> AnalyzeState:  # noqa: N802
    """Render the HTML + PDF reports to state['output_path']."""
    from pathlib import Path

    from microflow.reporting.assemble import assemble_report_data
    from microflow.reporting.html import render_html_report
    from microflow.reporting.pdf import render_pdf_report

    target = state["target"]
    output_path = Path(state.get("output_path", "report.pdf"))
    alpha = float(state.get("alpha", 0.1))

    qc_verdicts = state.get("qc_verdicts", ())
    report_data = assemble_report_data(
        title=f"MicroFlow analysis report - target={target}",
        predictions=state.get("predictions") or [],
        conformal_sets=state.get("conformal_sets") or [],
        shap_explanations=state.get("shap_explanations") or [],
        qc_verdicts=tuple(qc_verdicts),
        analyst_output=state.get("analyst_output"),
        target_alpha=alpha,
    )

    html_path = output_path.with_suffix(".html")
    render_html_report(report_data, output_path=html_path)
    render_pdf_report(report_data, output_path=output_path)
    return {**state, "report_data": report_data, "report_path": str(output_path)}
