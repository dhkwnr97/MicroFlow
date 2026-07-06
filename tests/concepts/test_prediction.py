"""Tests for ``microflow.concepts.prediction``."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from microflow.concepts.prediction import (
    ConformalPredictionSet,
    Prediction,
    SHAPExplanation,
)

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


class TestPrediction:
    def test_valid_binary(self) -> None:
        p = Prediction(
            sample_id="S1",
            class_labels=("healthy", "IBD"),
            probabilities=(0.3, 0.7),
            predicted_class="IBD",
        )
        assert p.predicted_class == "IBD"

    def test_argmax_disagreement_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"argmax|disagree"):
            Prediction(
                sample_id="S1",
                class_labels=("healthy", "IBD"),
                probabilities=(0.7, 0.3),
                predicted_class="IBD",
            )

    def test_probs_sum_not_one_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"sum"):
            Prediction(
                sample_id="S1",
                class_labels=("a", "b"),
                probabilities=(0.5, 0.4),
                predicted_class="a",
            )

    def test_negative_prob_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"non-negative"):
            Prediction(
                sample_id="S1",
                class_labels=("a", "b"),
                probabilities=(-0.1, 1.1),
                predicted_class="b",
            )

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"equal|match"):
            Prediction(
                sample_id="S1",
                class_labels=("a", "b", "c"),
                probabilities=(0.5, 0.5),
                predicted_class="a",
            )

    def test_predicted_class_must_be_known(self) -> None:
        with pytest.raises(ValidationError, match=r"not in"):
            Prediction(
                sample_id="S1",
                class_labels=("a", "b"),
                probabilities=(0.4, 0.6),
                predicted_class="c",
            )

    def test_is_frozen(self) -> None:
        p = Prediction(
            sample_id="S1",
            class_labels=("a", "b"),
            probabilities=(0.4, 0.6),
            predicted_class="b",
        )
        with pytest.raises(ValidationError):
            p.predicted_class = "a"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ConformalPredictionSet
# ---------------------------------------------------------------------------


class TestConformalPredictionSet:
    def test_valid_singleton_set(self) -> None:
        cps = ConformalPredictionSet(
            sample_id="S1",
            class_labels=("healthy", "IBD"),
            prediction_set=("IBD",),
            alpha=0.1,
            quantile=0.85,
        )
        assert cps.set_size == 1
        assert cps.is_abstain is False

    def test_ambiguous_set(self) -> None:
        cps = ConformalPredictionSet(
            sample_id="S1",
            class_labels=("healthy", "IBD"),
            prediction_set=("healthy", "IBD"),
            alpha=0.1,
            quantile=0.5,
        )
        assert cps.set_size == 2
        assert cps.is_abstain is True

    def test_empty_set_allowed(self) -> None:
        """Empty sets are unusual but valid - they signal that no class met the threshold."""
        cps = ConformalPredictionSet(
            sample_id="S1",
            class_labels=("a", "b"),
            prediction_set=(),
            alpha=0.1,
            quantile=0.99,
        )
        assert cps.set_size == 0
        assert cps.is_abstain is True

    def test_unknown_class_in_set_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"not in class_labels"):
            ConformalPredictionSet(
                sample_id="S1",
                class_labels=("a", "b"),
                prediction_set=("c",),
                alpha=0.1,
                quantile=0.5,
            )

    def test_duplicate_in_set_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"no duplicates|set"):
            ConformalPredictionSet(
                sample_id="S1",
                class_labels=("a", "b"),
                prediction_set=("a", "a"),
                alpha=0.1,
                quantile=0.5,
            )

    @pytest.mark.parametrize("bad_alpha", [0.0, 1.0, -0.1, 1.1])
    def test_alpha_range_rejected(self, bad_alpha: float) -> None:
        with pytest.raises(ValidationError):
            ConformalPredictionSet(
                sample_id="S1",
                class_labels=("a", "b"),
                prediction_set=("a",),
                alpha=bad_alpha,
                quantile=0.5,
            )

    def test_coverage_kind_per_cohort_diagnostic(self) -> None:
        """The 'per_cohort_diagnostic' label is the verbatim FINAL_AUDIT E1 phrasing."""
        cps = ConformalPredictionSet(
            sample_id="S1",
            class_labels=("a", "b"),
            prediction_set=("a",),
            alpha=0.1,
            quantile=0.5,
            coverage_kind="per_cohort_diagnostic",
        )
        assert cps.coverage_kind == "per_cohort_diagnostic"


# ---------------------------------------------------------------------------
# SHAPExplanation
# ---------------------------------------------------------------------------


class TestSHAPExplanation:
    def test_valid_construction(self) -> None:
        e = SHAPExplanation(
            sample_id="S1",
            model_target="lightgbm_classifier",
            feature_ids=("F1", "F2", "F3"),
            shap_values=np.array([0.3, -0.1, 0.05]),
            base_value=0.5,
        )
        assert e.shap_values.shape == (3,)
        assert e.shap_values.dtype == np.float64

    def test_top_k_by_absolute_value(self) -> None:
        e = SHAPExplanation(
            sample_id="S1",
            model_target="lightgbm_classifier",
            feature_ids=("a", "b", "c", "d"),
            shap_values=np.array([0.1, -0.4, 0.2, 0.05]),
            base_value=0.5,
        )
        top = e.top_k(2)
        # Largest magnitudes are |-0.4| and |0.2|, in that order.
        assert top[0][0] == "b"
        assert top[1][0] == "c"

    def test_top_k_zero_or_negative_rejected(self) -> None:
        e = SHAPExplanation(
            sample_id="S1",
            model_target="lightgbm_classifier",
            feature_ids=("a", "b"),
            shap_values=np.array([0.0, 0.0]),
            base_value=0.5,
        )
        with pytest.raises(ValueError):
            e.top_k(0)

    def test_2d_shap_values_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"1D"):
            SHAPExplanation(
                sample_id="S1",
                model_target="lightgbm_classifier",
                feature_ids=("a",),
                shap_values=np.zeros((2, 2)),
                base_value=0.5,
            )

    @pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
    def test_non_finite_rejected(self, bad_value: float) -> None:
        with pytest.raises(ValidationError, match=r"finite"):
            SHAPExplanation(
                sample_id="S1",
                model_target="lightgbm_classifier",
                feature_ids=("a", "b"),
                shap_values=np.array([0.1, bad_value]),
                base_value=0.5,
            )

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"match"):
            SHAPExplanation(
                sample_id="S1",
                model_target="lightgbm_classifier",
                feature_ids=("a", "b"),
                shap_values=np.array([0.1]),
                base_value=0.5,
            )

    def test_invalid_model_target_rejected(self) -> None:
        """Generative-flow SHAP is forbidden by the type system."""
        with pytest.raises(ValidationError):
            SHAPExplanation(
                sample_id="S1",
                model_target="rfm_flow",  # type: ignore[arg-type]
                feature_ids=("a",),
                shap_values=np.array([0.1]),
                base_value=0.5,
            )
