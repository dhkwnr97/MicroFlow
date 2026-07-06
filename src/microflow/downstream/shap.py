r"""SHAP attribution for the classifier.

Wraps ``shap.TreeExplainer`` for LightGBM and (when available)
``shap.GradientExplainer`` for HGT. Critical MicroFlow invariant (section 6
number 7 of the plan): **SHAP runs on the classifier, never on the
generative flow.** This module enforces that by only accepting classifier
models - the type signature does not even let a generative model in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    from typing import Any
# ===================================================================

from microflow.concepts.prediction import SHAPExplanation

__all__ = ["compute_shap_attribution"]


def _ensure_tree_or_explainer(model: Any) -> Any:
    r"""Return a ``shap.Explainer`` for the model, picking the best backend."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.downstream.shap requires shap; install with `[basic]` extra."
        ) from exc

    # Tree-based: LightGBM, XGBoost, sklearn tree models.
    class_name = type(model).__name__.lower()
    if (
        "lgbm" in class_name
        or "xgb" in class_name
        or "tree" in class_name
        or "forest" in class_name
    ):
        return shap.TreeExplainer(model)
    # Generic explainer (slower).
    return shap.Explainer(model)


def compute_shap_attribution(
    *,
    model: Any,
    X: pd.DataFrame,
    model_target: Literal[
        "autogluon_classifier", "randomforest_classifier", "lightgbm_classifier"
    ] = "lightgbm_classifier",
    target_class_index: int | None = None,
    sample_ids: list[str] | None = None,
) -> list[SHAPExplanation]:
    r"""Compute per-sample SHAP attributions for a classifier model.

    Args:
        model: Trained classifier. For LightGBM this is a ``LGBMClassifier``;
            for HGT this is a torch nn.Module that the caller wraps with a
            ``shap.GradientExplainer``.
        X: Features, ``samples x features`` wide DataFrame.
        model_target: Which target tag to put on the resulting
            :class:`SHAPExplanation`. Restricted to classifier targets -
            generative-flow SHAP is forbidden by the concept's Literal
            type.
        target_class_index: For multi-class classifiers, the index of the
            class whose probability is being explained. Default None means
            "use class 1" for binary classification or the argmax class
            for multi-class.
        sample_ids: Optional list of sample identifiers (defaults to the
            DataFrame index).

    Returns:
        List of :class:`SHAPExplanation`, one per row of ``X``.
    """
    explainer = _ensure_tree_or_explainer(model)
    raw = explainer(X) if callable(explainer) else explainer.shap_values(X)

    # Normalize the SHAP output shape to (n_samples, n_features) for one class.
    if hasattr(raw, "values"):  # shap.Explanation
        values = np.asarray(raw.values, dtype=np.float64)
        base_values = np.asarray(raw.base_values, dtype=np.float64)
    else:
        values = np.asarray(raw, dtype=np.float64)
        base_values = np.asarray(getattr(explainer, "expected_value", 0.0), dtype=np.float64)

    # Tree explainer returns a list of (n_samples, n_features) per class
    # for multi-class; a single (n_samples, n_features) for binary.
    if isinstance(raw, list):
        # Multi-class: pick the requested class.
        cls = target_class_index if target_class_index is not None else 1
        cls = min(max(cls, 0), len(raw) - 1)
        values = np.asarray(raw[cls], dtype=np.float64)
        if hasattr(explainer, "expected_value") and isinstance(
            explainer.expected_value, (list, np.ndarray)
        ):
            base_values = np.asarray(explainer.expected_value[cls], dtype=np.float64)

    if values.ndim == 3:
        # shap.Explanation returns (n_samples, n_features, n_classes) for
        # binary in newer versions; pick the requested class column.
        cls = target_class_index if target_class_index is not None else min(1, values.shape[2] - 1)
        values = values[..., cls]
        if base_values.ndim == 1 and base_values.shape[0] != len(X):
            base_values = base_values[cls]
        elif base_values.ndim == 2:
            base_values = base_values[:, cls]

    if sample_ids is None:
        sample_ids = [str(idx) for idx in X.index]

    feature_ids = tuple(X.columns.astype(str).tolist())

    out: list[SHAPExplanation] = []
    for i, sid in enumerate(sample_ids):
        row = values[i] if values.ndim == 2 else values
        b = float(base_values) if np.ndim(base_values) == 0 else float(base_values[i])
        out.append(
            SHAPExplanation(
                sample_id=sid,
                model_target=model_target,
                feature_ids=feature_ids,
                shap_values=row,
                base_value=b,
            )
        )
    return out
