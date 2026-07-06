"""Prediction-pipeline concepts: prediction, conformal set, SHAP explanation.

These concepts represent the *quantitative content* of the final report:

* :class:`Prediction` - one classifier output for one sample (class
  probabilities + the argmax). Used by the downstream HGT/LightGBM model.
* :class:`ConformalPredictionSet` - a split-conformal prediction set
  (Vovk et al. 2005; the standard ``mapie`` interface). Carries the
  prediction set (a subset of class labels), the calibration quantile, and
  the target miscoverage level alpha. **Important**: per FINAL_AUDIT
  section E1, the marginal coverage guarantee
  :math:`P(y \\in \\hat{C}(x)) \\ge 1 - \\alpha` holds *only* under
  exchangeability between calibration and test. Under leave-one-cohort-out
  cross-validation the held-out cohort is OOD - we therefore report per-cohort
  empirical coverage *as a diagnostic of cohort-shift severity*, not as a
  guarantee. The concept records all the information needed to communicate
  this correctly downstream.
* :class:`SHAPExplanation` - per-feature attribution values for one sample's
  prediction. SHAP runs on the classifier (LightGBM or HGT), never on the
  generative flow - see FINAL_04 section 6.3 and the manuscript-level
  invariant in the plan file section 6 number 7.
"""

from __future__ import annotations

from typing import Final, Literal, Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

__all__ = [
    "ConformalPredictionSet",
    "Prediction",
    "SHAPExplanation",
]


_CONCEPT_MODEL_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
)


_NUMPY_CONCEPT_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)


_PROBABILITY_SUM_ATOL: Final[float] = 1e-4


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


class Prediction(BaseModel):
    """A classifier prediction for one sample.

    Holds the class-probability vector (which must be a valid probability
    distribution: non-negative, sums to 1 within ``atol = 1e-4``) together
    with the corresponding class labels and the argmax label.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    sample_id: str = Field(..., min_length=1)
    class_labels: tuple[str, ...] = Field(
        ...,
        description="Class labels in the same order as ``probabilities``.",
    )
    probabilities: tuple[float, ...] = Field(
        ...,
        description="Class probabilities; non-negative, summing to 1.",
    )
    predicted_class: str = Field(
        ...,
        min_length=1,
        description="Argmax of probabilities. Must be one of ``class_labels``.",
    )

    @field_validator("class_labels", mode="after")
    @classmethod
    def _labels_unique_nonempty(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(v) < 2:
            raise ValueError(
                f"Prediction.class_labels must have at least 2 entries (binary "
                f"or multi-class). Got {len(v)}."
            )
        if len(set(v)) != len(v):
            raise ValueError("Prediction.class_labels must be unique.")
        for lab in v:
            if not lab:
                raise ValueError("Prediction.class_labels: empty label.")
        return v

    @field_validator("probabilities", mode="after")
    @classmethod
    def _probs_well_formed(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if len(v) == 0:
            raise ValueError("Prediction.probabilities must be non-empty.")
        arr = np.asarray(v, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Prediction.probabilities must be finite.")
        if (arr < 0.0).any():
            raise ValueError("Prediction.probabilities must be non-negative.")
        total = float(arr.sum())
        if abs(total - 1.0) > _PROBABILITY_SUM_ATOL:
            raise ValueError(
                f"Prediction.probabilities must sum to 1 (atol={_PROBABILITY_SUM_ATOL}), "
                f"got {total!r}."
            )
        return v

    @model_validator(mode="after")
    def _shape_and_argmax(self) -> Self:
        if len(self.class_labels) != len(self.probabilities):
            raise ValueError(
                "Prediction: len(class_labels) must equal len(probabilities). "
                f"Got {len(self.class_labels)} vs {len(self.probabilities)}."
            )
        if self.predicted_class not in self.class_labels:
            raise ValueError(
                f"Prediction.predicted_class {self.predicted_class!r} not in class_labels "
                f"{self.class_labels!r}."
            )
        argmax_label = self.class_labels[int(np.argmax(self.probabilities))]
        if argmax_label != self.predicted_class:
            raise ValueError(
                f"Prediction.predicted_class {self.predicted_class!r} disagrees with "
                f"argmax of probabilities (got {argmax_label!r})."
            )
        return self


# ---------------------------------------------------------------------------
# ConformalPredictionSet
# ---------------------------------------------------------------------------


CoverageInterpretation = Literal["marginal", "per_cohort_diagnostic"]
"""How the empirical coverage of a conformal predictor is to be reported.

* ``marginal``: under exchangeability, ``empirical >= 1 - alpha`` is a *guarantee*.
* ``per_cohort_diagnostic``: under leave-one-cohort-out CV, per-cohort
  empirical coverage is a *diagnostic of cohort-shift severity*, not a
  guarantee (FINAL_AUDIT section E1). The report MUST use this label.
"""


class ConformalPredictionSet(BaseModel):
    """Split-conformal prediction set for one sample.

    Invariants:
        * ``alpha`` (target miscoverage) is in (0, 1).
        * ``prediction_set`` is a subset of ``class_labels``. May be empty
          (rare, indicates calibration mass below the threshold for every
          class) or contain multiple labels (ambiguous - the abstention case).
        * ``quantile`` is the empirical (1 - alpha)-quantile of the
          calibration non-conformity scores; carried for reproducibility.
        * ``coverage_kind`` records the proper interpretation of any
          downstream coverage stat that compares ``prediction_set`` to the
          true label.

    Reference:
        Vovk, Gammerman, Shafer (2005). *Algorithmic Learning in a Random
        World*. The split-conformal recipe in particular: section 2.3.
        Angelopoulos & Bates (2023) gentle introduction.
    """

    model_config = _CONCEPT_MODEL_CONFIG

    sample_id: str = Field(..., min_length=1)
    class_labels: tuple[str, ...] = Field(
        ...,
        description="Class labels in a stable order.",
    )
    prediction_set: tuple[str, ...] = Field(
        ...,
        description=(
            "Subset of ``class_labels`` that the conformal predictor returns "
            "for this sample. May be empty or contain multiple labels."
        ),
    )
    alpha: float = Field(
        ...,
        gt=0.0,
        lt=1.0,
        description=(
            "Target miscoverage. The marginal-coverage guarantee is "
            "P(y in C(x)) >= 1 - alpha under exchangeability."
        ),
    )
    quantile: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Empirical (1 - alpha)-quantile of calibration non-conformity scores. "
            "Carried for reproducibility audits."
        ),
    )
    coverage_kind: CoverageInterpretation = Field(
        default="marginal",
        description=(
            "How to interpret downstream empirical coverage. "
            "Use 'per_cohort_diagnostic' when reporting per-cohort coverage "
            "under leave-one-cohort-out CV (FINAL_AUDIT section E1)."
        ),
    )

    @field_validator("class_labels", mode="after")
    @classmethod
    def _labels_unique_nonempty(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(v) < 2:
            raise ValueError("ConformalPredictionSet.class_labels must have at least 2 entries.")
        if len(set(v)) != len(v):
            raise ValueError("ConformalPredictionSet.class_labels must be unique.")
        return v

    @model_validator(mode="after")
    def _set_subset_of_labels(self) -> Self:
        unknown = [c for c in self.prediction_set if c not in self.class_labels]
        if unknown:
            raise ValueError(
                f"ConformalPredictionSet.prediction_set has labels not in class_labels: {unknown}."
            )
        if len(set(self.prediction_set)) != len(self.prediction_set):
            raise ValueError("ConformalPredictionSet.prediction_set must be a set (no duplicates).")
        return self

    @property
    def set_size(self) -> int:
        """Number of classes in the prediction set. 0 = empty, 1 = confident, >=2 = ambiguous."""
        return len(self.prediction_set)

    @property
    def is_abstain(self) -> bool:
        """Whether the set is "ambiguous" (size != 1)."""
        return self.set_size != 1


# ---------------------------------------------------------------------------
# SHAPExplanation
# ---------------------------------------------------------------------------


class SHAPExplanation(BaseModel):
    """Per-feature SHAP attribution for one prediction.

    SHAP values are real numbers (signed contributions to the model output)
    associated with each feature. Their absolute magnitude is the feature
    importance for *this particular sample*; the sign indicates whether the
    feature pushed the prediction toward the positive or negative class.

    Important MicroFlow invariant (FINAL_04 section 6.3 + plan file section 6
    number 7): SHAP is computed on the **classifier** (LightGBM or HGT),
    never on the generative flow. Attributions on the flow are silently
    meaningless because the vector field is condition-marginalized at
    training time.
    """

    model_config = _NUMPY_CONCEPT_CONFIG

    sample_id: str = Field(..., min_length=1)
    model_target: Literal[
        "autogluon_classifier", "randomforest_classifier", "lightgbm_classifier"
    ] = Field(
        ...,
        description=(
            "Which classifier the SHAP values were computed from. Restricted "
            "to classifier targets — generative-flow SHAP is forbidden (v6_03 §5; "
            "HGT was removed at v6)."
        ),
    )
    feature_ids: tuple[str, ...] = Field(
        ...,
        description="Feature identifiers in the order matching ``shap_values``.",
    )
    shap_values: np.ndarray = Field(
        ...,
        description="SHAP values per feature (signed real numbers, shape (n_features,)).",
    )
    base_value: float = Field(
        ...,
        description=(
            "Model's expected value over the background distribution. The "
            "predicted output equals base_value + sum(shap_values) by SHAP's "
            "local-accuracy axiom."
        ),
    )
    predicted_class: str | None = Field(
        default=None,
        description=(
            "Class whose probability these SHAP values explain (for multi-class). "
            "None for binary or regression."
        ),
    )

    @field_validator("feature_ids", mode="after")
    @classmethod
    def _features_unique_nonempty(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(v) == 0:
            raise ValueError("SHAPExplanation.feature_ids must be non-empty.")
        if len(set(v)) != len(v):
            raise ValueError("SHAPExplanation.feature_ids must be unique.")
        return v

    @field_validator("shap_values", mode="after")
    @classmethod
    def _shap_values_well_formed(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray):
            raise ValueError(
                f"SHAPExplanation.shap_values must be numpy.ndarray, got {type(v).__name__}"
            )
        if v.ndim != 1:
            raise ValueError(f"SHAPExplanation.shap_values must be 1D, got ndim={v.ndim}.")
        v64 = np.asarray(v, dtype=np.float64)
        if not np.isfinite(v64).all():
            raise ValueError("SHAPExplanation.shap_values must contain only finite values.")
        return v64

    @model_validator(mode="after")
    def _length_consistent(self) -> Self:
        if len(self.feature_ids) != self.shap_values.shape[0]:
            raise ValueError(
                f"SHAPExplanation: len(feature_ids)={len(self.feature_ids)} does not "
                f"match shap_values.shape[0]={self.shap_values.shape[0]}."
            )
        return self

    def top_k(self, k: int = 10) -> tuple[tuple[str, float], ...]:
        """Return the top-k features by absolute SHAP value, descending."""
        if k <= 0:
            raise ValueError(f"top_k: k must be positive, got {k}.")
        abs_vals = np.abs(self.shap_values)
        order = np.argsort(-abs_vals)[:k]
        return tuple((self.feature_ids[i], float(self.shap_values[i])) for i in order)
