r"""LightGBM classifier baseline on CLR features.

This is the always-on prediction path for MicroFlow. It works without
any of the Riemannian-flow-matching machinery, which lets a biologist
get a useful report from CLR features alone if the ``[train]`` extra is
not installed.

LightGBM (Ke et al. 2017) is a gradient-boosted decision tree model.
It handles compositional features well after CLR transform, requires
no hyperparameter tuning to produce a reasonable baseline, and gives
SHAP attributions cheaply via :mod:`shap`'s tree explainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "LightGBMConfig",
    "fit_lightgbm",
    "fit_lightgbm_auto",
    "predict_proba_lightgbm",
]


@dataclass(frozen=True)
class LightGBMConfig:
    r"""Hyperparameters for the baseline LightGBM classifier.

    Defaults chosen to be conservative for small microbiome cohorts
    (n_samples ~= hundreds to low thousands, n_features ~= hundreds).

    v5 invariant: ``class_weight="balanced"`` is the default per
    ``v5_03 section 5`` and ``v5_05 line 136``. Cohort class imbalance is the
    norm (e.g. GMrepo 67 percent IBD), and unbalanced LightGBM silently
    inflates the majority-class score. ``"balanced"`` reweights each sample
    inversely proportional to its class frequency. Set ``class_weight=None``
    if your cohort is genuinely balanced and you want to skip the reweight.
    """

    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = -1  # unlimited; LightGBM controls complexity via num_leaves.
    min_child_samples: int = 10
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 5
    reg_lambda: float = 1.0
    objective: str = "binary"  # or "multiclass" for >= 3 classes.
    class_weight: str | None = "balanced"
    random_seed: int = 20260514


def fit_lightgbm(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    config: LightGBMConfig | None = None,
    class_labels: tuple[str, ...] | None = None,
) -> Any:  # lightgbm.Booster
    r"""Train a LightGBM classifier on CLR (or relative-abundance) features.

    Args:
        X: ``samples x features`` wide DataFrame of features (typically CLR).
        y: ``(n_samples,)`` integer class indices (0-indexed) or string labels.
        config: Hyperparameters. ``None`` uses :class:`LightGBMConfig` defaults.
        class_labels: Optional tuple of class names corresponding to ``y``
            integer indices. If ``y`` is string-valued, this is derived
            automatically.

    Returns:
        A trained ``lightgbm.LGBMClassifier`` instance.

    Raises:
        ImportError: lightgbm is not installed; install the ``[basic]`` extra.
        ValueError: ``X`` and ``y`` length mismatch.
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.downstream.baseline requires lightgbm; "
            "install with `uv pip install 'microflow[basic]'`."
        ) from exc

    if len(X) != len(y):
        raise ValueError(f"fit_lightgbm: len(X)={len(X)} does not match len(y)={len(y)}.")
    if config is None:
        config = LightGBMConfig()

    # Coerce string labels to integers if needed.
    if y.dtype.kind in {"U", "O"}:
        labels = class_labels or tuple(sorted(set(map(str, y))))
        label_to_idx = {lab: i for i, lab in enumerate(labels)}
        y_int = np.array([label_to_idx[str(v)] for v in y], dtype=np.int64)
    else:
        y_int = y.astype(np.int64)
        if class_labels is None:
            labels = tuple(str(c) for c in sorted(set(y_int.tolist())))
        else:
            labels = class_labels

    n_classes = len(labels)
    objective = "binary" if n_classes == 2 else "multiclass"
    extra_kwargs: dict[str, Any] = {}
    if n_classes > 2:
        extra_kwargs["num_class"] = n_classes

    clf = lgb.LGBMClassifier(
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        max_depth=config.max_depth,
        min_child_samples=config.min_child_samples,
        feature_fraction=config.feature_fraction,
        bagging_fraction=config.bagging_fraction,
        bagging_freq=config.bagging_freq,
        reg_lambda=config.reg_lambda,
        objective=objective,
        class_weight=config.class_weight,  # v5 invariant: "balanced" by default.
        random_state=config.random_seed,
        verbose=-1,
        **extra_kwargs,
    )
    clf.fit(X, y_int)
    clf._microflow_class_labels = labels
    return clf


def fit_lightgbm_auto(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    class_labels: tuple[str, ...] | None = None,
    autotune: bool = True,
    time_budget_seconds: int = 600,
    metric: str = "ap",
    seed: int = 20260514,
) -> Any:
    """Biologist-friendly entry point: auto-tune by default, fall back to fixed config.

    v5 defaults (``v5_03 section 5``, ``v5_05 lines 121-184``):
        * ``time_budget_seconds=600`` (10 min per outer fold).
        * ``metric="ap"`` (AUPRC) - appropriate under cohort class imbalance.
        * FLAML internally enforces sample weights derived from ``"balanced"``
          class weights so the fitted model matches ``fit_lightgbm`` defaults.

    Default biologist UX: ``fit_lightgbm_auto(X, y)`` runs FLAML for 10
    minutes and returns the best model. ``autotune=False`` (or FLAML not
    installed) silently falls back to :func:`fit_lightgbm` with the
    conservative hand-picked defaults.

    Args:
        X: ``samples x features`` DataFrame.
        y: integer class indices or string labels.
        class_labels: Ordered class labels. Required when ``y`` is integer-valued;
            derived from ``y`` otherwise.
        autotune: If True (default), use FLAML. If False, use fixed defaults.
        time_budget_seconds: FLAML search budget in seconds (when ``autotune=True``).
        metric: FLAML optimization metric (``log_loss``/``roc_auc``/``accuracy``/
            ``f1``/``ap``).
        seed: Random seed.

    Returns:
        Trained ``lgb.LGBMClassifier`` with ``_microflow_class_labels`` attached.
        Same shape regardless of which path produced it - downstream code does
        not need to branch.
    """
    # Derive class labels if user passed integer y and no labels.
    if class_labels is None:
        if y.dtype.kind in {"U", "O"}:
            class_labels = tuple(sorted({str(v) for v in y}))
        else:
            class_labels = tuple(str(c) for c in sorted({int(c) for c in y.tolist()}))

    # Coerce string labels to integers for FLAML (which expects numeric y).
    if y.dtype.kind in {"U", "O"}:
        label_to_idx = {lab: i for i, lab in enumerate(class_labels)}
        y_int = np.array([label_to_idx[str(v)] for v in y], dtype=np.int64)
    else:
        y_int = y.astype(np.int64)

    # v6: AutoML is AutoGluon (``microflow.downstream.fit_autogluon``). The v5
    # FLAML autotune path was removed; ``autotune`` / ``time_budget_seconds`` /
    # ``metric`` are retained as accepted-but-ignored back-compat arguments so
    # existing callers keep working. For the benchmark-leading AutoML downstream
    # use ``microflow.downstream.fit_autogluon`` directly.
    del autotune, time_budget_seconds, metric, seed
    return fit_lightgbm(X, y_int, class_labels=class_labels)


def predict_proba_lightgbm(
    model: Any,
    X: pd.DataFrame,
) -> tuple[np.ndarray, tuple[str, ...]]:
    r"""Predict class probabilities and return them with the class-label order.

    Args:
        model: Trained classifier from :func:`fit_lightgbm`.
        X: ``samples x features`` DataFrame.

    Returns:
        Tuple ``(probabilities, class_labels)``:
            ``probabilities``: ``(n_samples, n_classes)`` float64 array.
            ``class_labels``: tuple of class names in column order.
    """
    proba = np.asarray(model.predict_proba(X), dtype=np.float64)
    labels: tuple[str, ...] = getattr(
        model,
        "_microflow_class_labels",
        tuple(str(c) for c in getattr(model, "classes_", range(proba.shape[1]))),
    )
    return proba, labels
