"""Tests for ``microflow.concepts.transforms``.

Pin the Aitchison-geometry invariants that downstream code assumes:
    * RelativeAbundance sums to 1 per sample (within atol=1e-4).
    * CLR sums to 0 per sample (within atol=1e-4) and contains finite floats.
    * BetaDiversity is square, symmetric, zero-diagonal, non-negative.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from microflow.concepts.transforms import (
    BetaDiversity,
    CLRTransformed,
    RelativeAbundance,
)

# ---------------------------------------------------------------------------
# RelativeAbundance
# ---------------------------------------------------------------------------


def _valid_relative_df() -> pd.DataFrame:
    """Per-sample proportions that sum to 1."""
    return pd.DataFrame(
        {
            "sample_id": ["S1", "S1", "S2", "S2"],
            "feature_id": ["F1", "F2", "F1", "F2"],
            "relative_abundance": [0.7, 0.3, 0.4, 0.6],
        }
    )


class TestRelativeAbundance:
    def test_accepts_valid_proportions(self) -> None:
        ra = RelativeAbundance(abundance=_valid_relative_df())
        assert ra.n_samples == 2

    def test_rejects_value_above_one(self) -> None:
        df = _valid_relative_df()
        df.loc[0, "relative_abundance"] = 1.5
        with pytest.raises(ValidationError, match=r"relative_abundance|le"):
            RelativeAbundance(abundance=df)

    def test_rejects_negative_value(self) -> None:
        df = _valid_relative_df()
        df.loc[0, "relative_abundance"] = -0.1
        with pytest.raises(ValidationError, match=r"relative_abundance|ge|negative"):
            RelativeAbundance(abundance=df)

    def test_rejects_per_sample_sum_not_one(self) -> None:
        """Sum-to-1 invariant: a single off-row breaks it."""
        df = pd.DataFrame(
            {
                "sample_id": ["S1", "S1"],
                "feature_id": ["F1", "F2"],
                "relative_abundance": [0.5, 0.4],  # sums to 0.9, not 1.0
            }
        )
        with pytest.raises(ValidationError, match=r"sum.*1|0\.9|invariant"):
            RelativeAbundance(abundance=df)

    def test_allows_sum_within_float_tolerance(self) -> None:
        """Float32 round-off must not trigger a spurious sum-violation."""
        df = pd.DataFrame(
            {
                "sample_id": ["S1", "S1"],
                "feature_id": ["F1", "F2"],
                "relative_abundance": [0.499999, 0.500001],  # sums to ~1.0
            }
        )
        ra = RelativeAbundance(abundance=df)
        assert ra.n_samples == 1

    def test_to_wide_shape(self) -> None:
        ra = RelativeAbundance(abundance=_valid_relative_df())
        wide = ra.to_wide()
        assert wide.shape == (2, 2)
        assert wide.loc["S1", "F1"] == pytest.approx(0.7)

    def test_is_frozen(self) -> None:
        ra = RelativeAbundance(abundance=_valid_relative_df())
        with pytest.raises(ValidationError):
            ra.abundance = _valid_relative_df()  # type: ignore[misc]


# ---------------------------------------------------------------------------
# CLRTransformed
# ---------------------------------------------------------------------------


def _valid_clr_df() -> pd.DataFrame:
    """Per-sample CLR values that sum to 0."""
    # For two features the CLR values are (+x, -x).
    return pd.DataFrame(
        {
            "sample_id": ["S1", "S1", "S2", "S2"],
            "feature_id": ["F1", "F2", "F1", "F2"],
            "clr_value": [+0.42, -0.42, -1.3, +1.3],
        }
    )


class TestCLRTransformed:
    def test_accepts_valid_clr(self) -> None:
        clr = CLRTransformed(values=_valid_clr_df())
        assert clr.n_samples == 2
        assert clr.pseudocount == 0.5

    def test_accepts_negative_values(self) -> None:
        """CLR values are unbounded reals - negatives are normal."""
        clr = CLRTransformed(values=_valid_clr_df())
        assert (clr.values["clr_value"] < 0).any()

    @pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_values(self, bad_value: float) -> None:
        df = _valid_clr_df()
        df.loc[0, "clr_value"] = bad_value
        # Force the row sums to remain ~0 so the finite-check fires before the
        # sum-to-zero check.
        df.loc[1, "clr_value"] = -bad_value if math.isfinite(-bad_value) else 0.0
        with pytest.raises(ValidationError, match=r"finite|pseudocount|inf|nan|sum"):
            CLRTransformed(values=df)

    def test_rejects_per_sample_sum_not_zero(self) -> None:
        df = pd.DataFrame(
            {
                "sample_id": ["S1", "S1"],
                "feature_id": ["F1", "F2"],
                "clr_value": [0.5, 0.5],  # sums to 1.0, not 0.0
            }
        )
        with pytest.raises(ValidationError, match=r"sum.*0|invariant"):
            CLRTransformed(values=df)

    def test_pseudocount_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            CLRTransformed(values=_valid_clr_df(), pseudocount=0.0)

    def test_pseudocount_is_recorded(self) -> None:
        clr = CLRTransformed(values=_valid_clr_df(), pseudocount=0.1)
        assert clr.pseudocount == pytest.approx(0.1)

    def test_to_wide_preserves_signs(self) -> None:
        clr = CLRTransformed(values=_valid_clr_df())
        wide = clr.to_wide()
        assert wide.loc["S1", "F1"] == pytest.approx(+0.42)
        assert wide.loc["S1", "F2"] == pytest.approx(-0.42)

    def test_is_frozen(self) -> None:
        clr = CLRTransformed(values=_valid_clr_df())
        with pytest.raises(ValidationError):
            clr.pseudocount = 0.1  # type: ignore[misc]


# ---------------------------------------------------------------------------
# BetaDiversity
# ---------------------------------------------------------------------------


def _valid_distances(n: int = 3) -> np.ndarray:
    """Build a symmetric, zero-diagonal, non-negative matrix."""
    rng = np.random.default_rng(seed=20260514)
    raw = rng.uniform(0.0, 1.0, size=(n, n))
    sym = (raw + raw.T) / 2.0
    np.fill_diagonal(sym, 0.0)
    return sym


class TestBetaDiversity:
    def test_accepts_valid_matrix(self) -> None:
        bd = BetaDiversity(
            sample_ids=("S1", "S2", "S3"),
            distances=_valid_distances(3),
            metric="bray_curtis",
        )
        assert bd.n_samples == 3

    def test_rejects_non_square(self) -> None:
        bad = np.zeros((3, 4))
        with pytest.raises(ValidationError, match=r"square|shape"):
            BetaDiversity(
                sample_ids=("S1", "S2", "S3"),
                distances=bad,
                metric="euclidean",
            )

    def test_rejects_shape_mismatch_with_ids(self) -> None:
        with pytest.raises(ValidationError, match=r"shape|len"):
            BetaDiversity(
                sample_ids=("S1", "S2"),
                distances=_valid_distances(3),
                metric="euclidean",
            )

    def test_rejects_non_zero_diagonal(self) -> None:
        d = _valid_distances(3)
        d[0, 0] = 0.5
        with pytest.raises(ValidationError, match=r"diag"):
            BetaDiversity(
                sample_ids=("S1", "S2", "S3"),
                distances=d,
                metric="euclidean",
            )

    def test_rejects_asymmetric(self) -> None:
        d = _valid_distances(3)
        d[0, 1] = 0.9
        d[1, 0] = 0.1  # break symmetry
        with pytest.raises(ValidationError, match=r"symmetric"):
            BetaDiversity(
                sample_ids=("S1", "S2", "S3"),
                distances=d,
                metric="euclidean",
            )

    def test_rejects_negative_entries(self) -> None:
        d = _valid_distances(3)
        d[0, 1] = -0.1
        d[1, 0] = -0.1
        with pytest.raises(ValidationError, match=r"non-negative|negative"):
            BetaDiversity(
                sample_ids=("S1", "S2", "S3"),
                distances=d,
                metric="euclidean",
            )

    @pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_entries(self, bad_value: float) -> None:
        d = _valid_distances(3)
        d[0, 1] = bad_value
        d[1, 0] = bad_value
        with pytest.raises(ValidationError, match=r"finite|inf|nan|negative"):
            BetaDiversity(
                sample_ids=("S1", "S2", "S3"),
                distances=d,
                metric="euclidean",
            )

    def test_unknown_metric_rejected(self) -> None:
        with pytest.raises(ValidationError):
            BetaDiversity(
                sample_ids=("S1", "S2"),
                distances=_valid_distances(2),
                metric="made_up_metric",  # type: ignore[arg-type]
            )

    def test_duplicate_ids_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"unique"):
            BetaDiversity(
                sample_ids=("S1", "S1"),
                distances=_valid_distances(2),
                metric="euclidean",
            )

    def test_promotes_to_float64(self) -> None:
        d32 = _valid_distances(3).astype(np.float32)
        bd = BetaDiversity(
            sample_ids=("S1", "S2", "S3"),
            distances=d32,
            metric="euclidean",
        )
        assert bd.distances.dtype == np.float64

    def test_as_dataframe(self) -> None:
        bd = BetaDiversity(
            sample_ids=("S1", "S2"),
            distances=_valid_distances(2),
            metric="euclidean",
        )
        df = bd.as_dataframe()
        assert list(df.index) == ["S1", "S2"]
        assert list(df.columns) == ["S1", "S2"]

    def test_is_frozen(self) -> None:
        bd = BetaDiversity(
            sample_ids=("S1", "S2"),
            distances=_valid_distances(2),
            metric="euclidean",
        )
        with pytest.raises(ValidationError):
            bd.metric = "jaccard"  # type: ignore[misc]
