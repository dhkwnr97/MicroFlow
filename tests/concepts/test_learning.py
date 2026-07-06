"""Tests for ``microflow.concepts.learning``.

The ``LatentVector`` invariants are *especially* important - they are the
last gate against the boundary-blow-up failure mode of the Poincare ball.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from microflow.concepts.learning import EmbeddingVector, LatentVector

# ---------------------------------------------------------------------------
# EmbeddingVector
# ---------------------------------------------------------------------------


class TestEmbeddingVector:
    def test_accepts_valid_2d_embeddings(self) -> None:
        v = np.random.default_rng(seed=1).standard_normal((4, 256)).astype(np.float32)
        ev = EmbeddingVector(sample_ids=("S1", "S2", "S3", "S4"), vectors=v)
        assert ev.n_samples == 4
        assert ev.embedding_dim == 256

    def test_rejects_1d_vectors(self) -> None:
        v = np.zeros(256, dtype=np.float32)
        with pytest.raises(ValidationError, match=r"2D|ndim"):
            EmbeddingVector(sample_ids=("S1",), vectors=v)

    def test_rejects_shape_mismatch(self) -> None:
        v = np.zeros((3, 256), dtype=np.float32)
        with pytest.raises(ValidationError, match=r"shape"):
            EmbeddingVector(sample_ids=("S1", "S2"), vectors=v)

    @pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite(self, bad_value: float) -> None:
        v = np.zeros((2, 4), dtype=np.float32)
        v[0, 0] = bad_value
        with pytest.raises(ValidationError, match=r"finite"):
            EmbeddingVector(sample_ids=("S1", "S2"), vectors=v)

    def test_promotes_to_float32(self) -> None:
        v = np.zeros((2, 4), dtype=np.float64)
        ev = EmbeddingVector(sample_ids=("S1", "S2"), vectors=v)
        assert ev.vectors.dtype == np.float32

    def test_duplicate_ids_rejected(self) -> None:
        v = np.zeros((2, 4), dtype=np.float32)
        with pytest.raises(ValidationError, match=r"unique"):
            EmbeddingVector(sample_ids=("S1", "S1"), vectors=v)

    def test_is_frozen(self) -> None:
        v = np.zeros((1, 4), dtype=np.float32)
        ev = EmbeddingVector(sample_ids=("S1",), vectors=v)
        with pytest.raises(ValidationError):
            ev.model_name = "OTHER"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# LatentVector - Poincare-ball invariants
# ---------------------------------------------------------------------------


def _safe_inside_ball(n: int = 3, dim: int = 32, scale: float = 0.5) -> np.ndarray:
    """Generate well-inside-the-ball latent coordinates."""
    rng = np.random.default_rng(seed=20260514)
    raw = rng.standard_normal((n, dim))
    # Scale every row so its norm is at most ``scale`` (safely inside).
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return raw / norms * scale


class TestLatentVector:
    def test_accepts_well_inside_ball(self) -> None:
        z = _safe_inside_ball(n=3, dim=32, scale=0.5)
        lv = LatentVector(sample_ids=("S1", "S2", "S3"), coordinates=z)
        assert lv.n_samples == 3
        assert lv.dim == 32
        assert lv.max_norm < 1.0 - 1e-5

    def test_promotes_to_float64(self) -> None:
        z = _safe_inside_ball().astype(np.float32)
        lv = LatentVector(sample_ids=("S1", "S2", "S3"), coordinates=z)
        assert lv.coordinates.dtype == np.float64

    def test_rejects_point_on_boundary(self) -> None:
        """A point with ||z|| == 1 (or close) breaks the conformal metric."""
        z = np.zeros((1, 32))
        z[0, 0] = 0.999999  # within 1e-6 of the boundary
        with pytest.raises(ValidationError, match=r"boundary|projx|invariant"):
            LatentVector(sample_ids=("S1",), coordinates=z)

    def test_rejects_point_outside_ball(self) -> None:
        z = np.zeros((1, 32))
        z[0, 0] = 1.5
        with pytest.raises(ValidationError, match=r"boundary|projx|invariant"):
            LatentVector(sample_ids=("S1",), coordinates=z)

    def test_rejects_1d_coordinates(self) -> None:
        z = np.zeros(32)
        with pytest.raises(ValidationError, match=r"2D|ndim"):
            LatentVector(sample_ids=("S1",), coordinates=z)

    @pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
    def test_rejects_non_finite_coordinates(self, bad_value: float) -> None:
        z = np.zeros((1, 32))
        z[0, 0] = bad_value
        with pytest.raises(ValidationError, match=r"finite"):
            LatentVector(sample_ids=("S1",), coordinates=z)

    def test_curvature_must_be_positive(self) -> None:
        z = _safe_inside_ball()
        with pytest.raises(ValidationError):
            LatentVector(
                sample_ids=("S1", "S2", "S3"),
                coordinates=z,
                curvature=0.0,
            )

    def test_at_max_safe_norm_is_accepted(self) -> None:
        """The boundary bound is closed at 1 - 1e-5 - exactly that value passes."""
        z = np.zeros((1, 32))
        z[0, 0] = 1.0 - 1e-5
        lv = LatentVector(sample_ids=("S1",), coordinates=z)
        assert lv.max_norm == pytest.approx(1.0 - 1e-5)

    def test_is_frozen(self) -> None:
        z = _safe_inside_ball(n=1, dim=32, scale=0.5)
        lv = LatentVector(sample_ids=("S1",), coordinates=z)
        with pytest.raises(ValidationError):
            lv.curvature = 2.0  # type: ignore[misc]

    def test_shape_mismatch_rejected(self) -> None:
        z = _safe_inside_ball(n=3, dim=32, scale=0.5)
        with pytest.raises(ValidationError, match=r"match|len"):
            LatentVector(sample_ids=("S1", "S2"), coordinates=z)
