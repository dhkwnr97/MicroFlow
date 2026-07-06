"""``pred_interpret`` MCP sub-server: predict, explain, narrate."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from microflow.concepts.prediction import (
    ConformalPredictionSet,
    Prediction,
    SHAPExplanation,
)
from microflow.downstream.baseline import fit_lightgbm, predict_proba_lightgbm
from microflow.downstream.conformal import (
    calibrate_split_conformal,
    predict_conformal_sets,
)
from microflow.downstream.shap import compute_shap_attribution

__all__ = ["register"]


class PredictInput(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )
    train_features_csv: str
    train_labels_csv: str
    test_features_csv: str
    cal_features_csv: str
    cal_labels_csv: str
    alpha: float = Field(default=0.1, gt=0.0, lt=1.0)
    target_label_column: str = Field(default="target")
    sample_id_column: str = Field(default="sample_id")


class PredictOutput(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )
    predictions: tuple[Prediction, ...]
    conformal_sets: tuple[ConformalPredictionSet, ...]


class ExplainInput(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )
    train_features_csv: str
    train_labels_csv: str
    sample_features_csv: str
    target_label_column: str = Field(default="target")
    sample_id_column: str = Field(default="sample_id")
    model_target: Literal["lightgbm_classifier"] = Field(default="lightgbm_classifier")


class ExplainOutput(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", arbitrary_types_allowed=True
    )
    explanations: tuple[SHAPExplanation, ...]


def _read_features(path: str, sample_id_col: str) -> pd.DataFrame:
    df = pd.read_csv(path).set_index(sample_id_col)
    return df


def _read_labels(path: str, label_col: str, sample_id_col: str) -> pd.Series:
    df = pd.read_csv(path)
    return df.set_index(sample_id_col)[label_col]


def register(app: Any) -> None:
    @app.tool(
        name="predict",
        description="Train LightGBM, calibrate split-conformal, predict on a test set.",
    )
    def _predict(input: PredictInput) -> PredictOutput:
        X_tr = _read_features(input.train_features_csv, input.sample_id_column)
        y_tr_series = _read_labels(
            input.train_labels_csv, input.target_label_column, input.sample_id_column
        )
        X_cal = _read_features(input.cal_features_csv, input.sample_id_column)
        y_cal_series = _read_labels(
            input.cal_labels_csv, input.target_label_column, input.sample_id_column
        )
        X_te = _read_features(input.test_features_csv, input.sample_id_column)

        # Align labels with feature index order.
        y_tr = y_tr_series.reindex(X_tr.index).to_numpy()
        y_cal_aligned = y_cal_series.reindex(X_cal.index).to_numpy()
        classes = tuple(sorted({str(v) for v in y_tr}))
        label_to_idx = {c: i for i, c in enumerate(classes)}
        y_tr_int = np.array([label_to_idx[str(v)] for v in y_tr], dtype=np.int64)
        y_cal_int = np.array([label_to_idx[str(v)] for v in y_cal_aligned], dtype=np.int64)

        model = fit_lightgbm(X_tr, y_tr_int, class_labels=classes)
        calibration = calibrate_split_conformal(
            model=model, X_cal=X_cal, y_cal=y_cal_int, alpha=input.alpha
        )
        proba, _ = predict_proba_lightgbm(model, X_te)
        predictions = tuple(
            Prediction(
                sample_id=str(X_te.index[i]),
                class_labels=classes,
                probabilities=tuple(float(p) for p in proba[i]),
                predicted_class=classes[int(np.argmax(proba[i]))],
            )
            for i in range(len(X_te))
        )
        conformal_sets = tuple(
            predict_conformal_sets(
                model=model,
                calibration=calibration,
                X_test=X_te,
                sample_ids=[str(s) for s in X_te.index],
            )
        )
        return PredictOutput(predictions=predictions, conformal_sets=conformal_sets)

    @app.tool(
        name="explain",
        description="Compute SHAP attributions for a LightGBM classifier on the given samples.",
    )
    def _explain(input: ExplainInput) -> ExplainOutput:
        X_tr = _read_features(input.train_features_csv, input.sample_id_column)
        y_tr_series = _read_labels(
            input.train_labels_csv, input.target_label_column, input.sample_id_column
        )
        X_s = _read_features(input.sample_features_csv, input.sample_id_column)
        y_tr = y_tr_series.reindex(X_tr.index).to_numpy()
        classes = tuple(sorted({str(v) for v in y_tr}))
        label_to_idx = {c: i for i, c in enumerate(classes)}
        y_tr_int = np.array([label_to_idx[str(v)] for v in y_tr], dtype=np.int64)
        model = fit_lightgbm(X_tr, y_tr_int, class_labels=classes)
        explanations = compute_shap_attribution(
            model=model,
            X=X_s,
            model_target=input.model_target,
            sample_ids=[str(s) for s in X_s.index],
        )
        return ExplainOutput(explanations=tuple(explanations))
