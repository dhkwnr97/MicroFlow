"""Tests for ``microflow.concepts.samples``."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from microflow.concepts.samples import BatchVar, Cohort, ConditioningContext


class TestCohort:
    def test_minimal_construction(self) -> None:
        c = Cohort(cohort_id="HMP2_v1", n_samples=132, modality="shotgun_dna")
        assert c.population == "unknown"
        assert c.disease_focus is None

    def test_n_samples_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            Cohort(cohort_id="x", n_samples=0, modality="16s_v4")

    def test_unknown_modality_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Cohort(cohort_id="x", n_samples=1, modality="rna_seq")  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        c = Cohort(cohort_id="x", n_samples=1, modality="16s_v4")
        with pytest.raises(ValidationError):
            c.n_samples = 2  # type: ignore[misc]


class TestBatchVar:
    def test_minimal_construction(self) -> None:
        bv = BatchVar(
            name="sequencing_center",
            levels=("broad", "jcvi"),
            assignments={"S1": "broad", "S2": "jcvi"},
        )
        assert bv.n_levels == 2
        assert bv.n_samples == 2

    def test_levels_below_two_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"at least 2"):
            BatchVar(
                name="x",
                levels=("only",),
                assignments={"S1": "only"},
            )

    def test_unknown_label_in_assignment_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"not in"):
            BatchVar(
                name="x",
                levels=("a", "b"),
                assignments={"S1": "c"},
            )

    def test_empty_assignments_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"non-empty"):
            BatchVar(
                name="x",
                levels=("a", "b"),
                assignments={},
            )

    def test_duplicate_levels_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"unique"):
            BatchVar(
                name="x",
                levels=("a", "a"),
                assignments={"S1": "a"},
            )

    def test_is_frozen(self) -> None:
        bv = BatchVar(
            name="x",
            levels=("a", "b"),
            assignments={"S1": "a"},
        )
        with pytest.raises(ValidationError):
            bv.name = "y"  # type: ignore[misc]


class TestConditioningContext:
    def test_minimal_construction(self) -> None:
        cc = ConditioningContext(
            disease="IBD",
            cohort_id="HMP2_v1",
            modality="shotgun_dna",
        )
        assert cc.population == "unknown"
        assert cc.cfg_drop_prob == 0.1

    def test_cfg_drop_prob_out_of_range_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ConditioningContext(
                disease="x",
                cohort_id="x",
                modality="16s_v4",
                cfg_drop_prob=1.5,
            )
        with pytest.raises(ValidationError):
            ConditioningContext(
                disease="x",
                cohort_id="x",
                modality="16s_v4",
                cfg_drop_prob=-0.1,
            )

    def test_unknown_population_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ConditioningContext(
                disease="x",
                cohort_id="x",
                modality="16s_v4",
                population="martian",  # type: ignore[arg-type]
            )

    def test_is_frozen(self) -> None:
        cc = ConditioningContext(disease="x", cohort_id="x", modality="16s_v4")
        with pytest.raises(ValidationError):
            cc.disease = "y"  # type: ignore[misc]
