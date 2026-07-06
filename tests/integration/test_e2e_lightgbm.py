"""End-to-end integration test for the LightGBM-baseline analyze path.

Exercises the path a biologist actually uses with the toy fixture:

    1. read abundance + metadata
    2. validate
    3. CLR transform
    4. fit LightGBM
    5. split-conformal calibrate
    6. predict on a held-out slice
    7. SHAP attributions
    8. assemble + render HTML (no analyst - we do not call an LLM in CI)

The HTML must contain the FINAL_AUDIT section E1 caveat verbatim.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from microflow.concepts.prediction import Prediction
from microflow.downstream.baseline import fit_lightgbm, predict_proba_lightgbm
from microflow.downstream.conformal import (
    calibrate_split_conformal,
    empirical_coverage,
    predict_conformal_sets,
)
from microflow.downstream.shap import compute_shap_attribution
from microflow.io.normalize import counts_to_clr
from microflow.io.readers import read_abundance
from microflow.io.validators import validate
from microflow.reporting.assemble import assemble_report_data
from microflow.reporting.html import render_html_report
from microflow.reporting.language import CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT

# Location of the toy fixture relative to the repo root.
FIXTURE_ABUNDANCE = Path(__file__).resolve().parents[2] / "examples" / "data" / "toy_abundance.csv"
FIXTURE_METADATA = Path(__file__).resolve().parents[2] / "examples" / "data" / "toy_metadata.csv"


pytestmark = pytest.mark.integration


def test_read_validate_clr_pipeline_runs() -> None:
    report = validate(
        abundance_path=FIXTURE_ABUNDANCE,
        metadata_path=FIXTURE_METADATA,
        feature_kind="OTU",
        layout="wide",
    )
    assert report.ok, "\n".join(v.message for v in report.verdicts if v.status == "fail")
    assert report.abundance is not None
    assert report.metadata is not None
    assert report.abundance.n_samples == 20
    assert report.abundance.n_features == 10


def test_clr_transform_round_trip() -> None:
    table = read_abundance(FIXTURE_ABUNDANCE, layout="wide", feature_kind="OTU")
    clr = counts_to_clr(table, pseudocount=0.5)
    # Sum-to-zero per sample is enforced by the concept validator; just smoke-check.
    assert clr.n_samples == 20
    assert clr.n_features == 10
    # Numerical: per-sample sum is within atol=1e-4 of 0.
    sums = clr.values.groupby("sample_id")["clr_value"].sum()
    assert (sums.abs() < 1e-4).all()


def test_end_to_end_lightgbm_pipeline(tmp_path: Path) -> None:
    # Step 1-3: validate + CLR.
    rep = validate(
        abundance_path=FIXTURE_ABUNDANCE,
        metadata_path=FIXTURE_METADATA,
        feature_kind="OTU",
        layout="wide",
    )
    assert rep.ok
    assert rep.abundance is not None
    assert rep.metadata is not None
    clr = counts_to_clr(rep.abundance)
    X = clr.to_wide()
    meta = rep.metadata.set_index("sample_id")
    common = [s for s in X.index if s in meta.index]
    X = X.loc[common]
    y_str = meta.loc[common, "Disease"].astype(str).to_numpy()
    classes = tuple(sorted(set(y_str.tolist())))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([label_to_idx[v] for v in y_str], dtype=np.int64)

    # Step 4-6: train / calibrate / test split.
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    train_idx = perm[:10]
    cal_idx = perm[10:15]
    test_idx = perm[15:]
    model = fit_lightgbm(X.iloc[train_idx], y[train_idx], class_labels=classes)
    calibration = calibrate_split_conformal(
        model=model, X_cal=X.iloc[cal_idx], y_cal=y[cal_idx], alpha=0.2
    )
    proba, _ = predict_proba_lightgbm(model, X.iloc[test_idx])
    predictions = [
        Prediction(
            sample_id=str(X.index[test_idx[i]]),
            class_labels=classes,
            probabilities=tuple(float(p) for p in proba[i]),
            predicted_class=classes[int(np.argmax(proba[i]))],
        )
        for i in range(len(test_idx))
    ]
    conformal_sets = predict_conformal_sets(
        model=model,
        calibration=calibration,
        X_test=X.iloc[test_idx],
        sample_ids=[str(s) for s in X.iloc[test_idx].index],
    )
    coverage = empirical_coverage(
        prediction_sets=conformal_sets,
        y_true=[classes[i] for i in y[test_idx]],
    )
    assert 0.0 <= coverage <= 1.0

    # Step 7: SHAP attributions on the test samples.
    shap_explanations = compute_shap_attribution(
        model=model,
        X=X.iloc[test_idx],
        model_target="lightgbm_classifier",
        sample_ids=[str(s) for s in X.iloc[test_idx].index],
    )
    assert len(shap_explanations) == len(test_idx)

    # Step 8: assemble + render HTML, assert caveat appears verbatim.
    report_data = assemble_report_data(
        title="MicroFlow toy integration test",
        predictions=predictions,
        conformal_sets=conformal_sets,
        shap_explanations=shap_explanations,
        qc_verdicts=tuple(rep.verdicts),
        analyst_output=None,
        target_alpha=0.2,
    )
    html_path = tmp_path / "report.html"
    html = render_html_report(report_data, output_path=html_path)
    assert html_path.exists()
    assert CONFORMAL_COVERAGE_DIAGNOSTIC_CAVEAT in html, (
        "Report HTML must include the verbatim FINAL_AUDIT section E1 caveat."
    )
