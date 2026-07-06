r"""Learned-representation concepts: embedding vector and latent vector.

* :class:`EmbeddingVector` - output of the MGM foundation model. 256-dim
  Euclidean float32 representation per sample. No geometric constraint.
* :class:`LatentVector` - point on the open Poincare ball used by Paper 2's
  Riemannian Conditional Flow Matching. 32-dim by default (per FINAL_03
  section 1; DEPP 2022 saturation argument) and *strictly inside* the ball:

  .. math::

      \\| z \\|_2 < 1 - \\varepsilon, \\quad \\varepsilon = 10^{-5}.

  This boundary buffer is the single most important numerical invariant of
  the manifold layer - see ``.claude/rules/hyperbolic-numerics.md`` and
  ``paper2_latentflow/CLAUDE.md`` line 50 (the ``projx`` rule). Points that
  touch the boundary blow up the hyperbolic metric and produce NaN gradients
  within tens of iterations. Enforcing the buffer at the concept boundary
  catches the bug before it reaches the trainer.

Both concepts support either a single point or a batch of points. Storage
shape is always ``(n, dim)`` with ``n >= 1``. For a single point pass a
``(1, dim)`` array, not a ``(dim,)`` array - this avoids ambiguity at
function boundaries where a 1D ndarray could be either one sample or a
length-d batch.
"""

from __future__ import annotations

from typing import Final, Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

__all__ = [
    "EmbeddingVector",
    "LatentVector",
]


_NUMPY_CONCEPT_CONFIG: Final[ConfigDict] = ConfigDict(
    strict=True,
    frozen=True,
    extra="forbid",
    validate_assignment=True,
    arbitrary_types_allowed=True,
)


# Poincare-ball boundary buffer, per FINAL_04 section 1.4 and
# paper2_latentflow/CLAUDE.md "Numerical stability rules":
#
#   "After every operation producing a candidate point, project back
#    inside via ``projx`` enforcing ``||z|| <= 1 - 1e-5``."
#
# We enforce the same bound at the concept boundary so badly-formed
# latent points can never enter the pipeline.
_POINCARE_BOUNDARY_BUFFER: Final[float] = 1e-5
_POINCARE_MAX_NORM: Final[float] = 1.0 - _POINCARE_BOUNDARY_BUFFER


# ---------------------------------------------------------------------------
# EmbeddingVector
# ---------------------------------------------------------------------------


class EmbeddingVector(BaseModel):
    r"""Euclidean embedding from the MGM foundation model.

    Shape: ``(n_samples, embedding_dim)``. Default ``embedding_dim`` is 256
    (the MGM output dimension) but the concept does not hard-code that value;
    callers can use it for other Euclidean embeddings of arbitrary width.

    Float32 by convention (matches MGM's ONNX export). Values are unbounded
    reals; the only invariants are shape, dtype, and finiteness.
    """

    model_config = _NUMPY_CONCEPT_CONFIG

    sample_ids: tuple[str, ...] = Field(
        ...,
        description="Sample identifiers in row order.",
    )
    vectors: np.ndarray = Field(
        ...,
        description=(
            "Embedding matrix, shape (n_samples, embedding_dim), dtype float32. "
            "Values are unbounded reals but must be finite."
        ),
    )
    model_name: str = Field(
        default="MGM",
        min_length=1,
        description="Name of the source embedding model.",
    )
    model_version: str = Field(
        default="unspecified",
        min_length=1,
        description="Version tag of the source embedding model.",
    )

    @field_validator("vectors", mode="after")
    @classmethod
    def _well_formed_matrix(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray):
            raise ValueError(
                f"EmbeddingVector.vectors must be numpy.ndarray, got {type(v).__name__}"
            )
        if v.ndim != 2:
            raise ValueError(f"EmbeddingVector.vectors must be 2D (n, dim), got ndim={v.ndim}")
        if v.shape[0] == 0 or v.shape[1] == 0:
            raise ValueError(f"EmbeddingVector.vectors must be non-empty, got shape {v.shape}")
        # Promote to float32 (MGM convention).
        v32 = np.asarray(v, dtype=np.float32)
        if not np.isfinite(v32).all():
            raise ValueError(
                "EmbeddingVector.vectors must contain only finite values (no NaN, no inf)."
            )
        return v32

    @field_validator("sample_ids", mode="after")
    @classmethod
    def _ids_well_formed(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(v) == 0:
            raise ValueError("EmbeddingVector.sample_ids must be non-empty.")
        if len(set(v)) != len(v):
            raise ValueError("EmbeddingVector.sample_ids must be unique.")
        for sid in v:
            if not sid or any(ch.isspace() for ch in sid):
                raise ValueError(f"EmbeddingVector.sample_ids: invalid id {sid!r}.")
        return v

    @model_validator(mode="after")
    def _shape_consistent(self) -> Self:
        n = len(self.sample_ids)
        if self.vectors.shape[0] != n:
            raise ValueError(
                f"EmbeddingVector: vectors.shape[0]={self.vectors.shape[0]} does not "
                f"match len(sample_ids)={n}."
            )
        return self

    @property
    def n_samples(self) -> int:
        return self.vectors.shape[0]

    @property
    def embedding_dim(self) -> int:
        return self.vectors.shape[1]


# ---------------------------------------------------------------------------
# LatentVector
# ---------------------------------------------------------------------------


class LatentVector(BaseModel):
    r"""Point(s) on the open Poincare ball used by Paper 2's RFM.

    The Poincare ball model of hyperbolic geometry is the unit ball
    :math:`\\mathbb{B}^d = \\{ z \\in \\mathbb{R}^d : \\| z \\| < 1 \\}` equipped
    with the conformal metric

    .. math::

        g_z = \\lambda_z^2 \\, g^{E}, \\quad
        \\lambda_z = \\frac{2}{1 - \\| z \\|^2}.

    Critical invariants (verified at construction):

    * **Shape**: ``(n_samples, dim)``, ``dim == 32`` by default.
    * **Dtype**: ``float64``. Float32 on the Poincare ball blows up near the
      boundary (per FINAL_04 section 1.4); the manifold layer enforces 64-bit
      end-to-end, so we promote at the concept boundary.
    * **Inside-ball bound**: :math:`\\| z \\|_2 \\le 1 - 10^{-5}`. This is the
      ``projx`` invariant from ``paper2_latentflow/CLAUDE.md`` line 50 -
      points within :math:`10^{-5}` of the boundary produce NaN gradients
      within tens of training iterations.
    * **Curvature**: ``c == 1`` (the canonical unit Poincare ball). Other
      curvatures are easily supported by scaling; keeping ``c == 1`` here
      matches the rest of the manifold layer.
    """

    model_config = _NUMPY_CONCEPT_CONFIG

    sample_ids: tuple[str, ...] = Field(
        ...,
        description="Sample identifiers in row order.",
    )
    coordinates: np.ndarray = Field(
        ...,
        description=(
            "Latent coordinates on the Poincare ball, shape (n_samples, dim), "
            "dtype float64. Norm strictly less than 1 - 1e-5 per row."
        ),
    )
    curvature: float = Field(
        default=1.0,
        gt=0.0,
        description="Poincare-ball curvature parameter c. Fixed at 1.0 in MicroFlow.",
    )

    @field_validator("coordinates", mode="after")
    @classmethod
    def _coords_well_formed(cls, v: np.ndarray) -> np.ndarray:
        if not isinstance(v, np.ndarray):
            raise ValueError(
                f"LatentVector.coordinates must be numpy.ndarray, got {type(v).__name__}"
            )
        if v.ndim != 2:
            raise ValueError(
                f"LatentVector.coordinates must be 2D (n, dim), got ndim={v.ndim}. "
                "For a single point, pass a (1, dim) array."
            )
        if v.shape[0] == 0 or v.shape[1] == 0:
            raise ValueError(f"LatentVector.coordinates must be non-empty, got shape {v.shape}")
        # Promote to float64 for manifold arithmetic.
        v64 = np.asarray(v, dtype=np.float64)
        if not np.isfinite(v64).all():
            raise ValueError("LatentVector.coordinates must contain only finite values.")
        return v64

    @field_validator("sample_ids", mode="after")
    @classmethod
    def _ids_well_formed(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if len(v) == 0:
            raise ValueError("LatentVector.sample_ids must be non-empty.")
        if len(set(v)) != len(v):
            raise ValueError("LatentVector.sample_ids must be unique.")
        for sid in v:
            if not sid or any(ch.isspace() for ch in sid):
                raise ValueError(f"LatentVector.sample_ids: invalid id {sid!r}.")
        return v

    @model_validator(mode="after")
    def _shape_and_inside_ball(self) -> Self:
        n = len(self.sample_ids)
        if self.coordinates.shape[0] != n:
            raise ValueError(
                f"LatentVector: coordinates.shape[0]={self.coordinates.shape[0]} "
                f"does not match len(sample_ids)={n}."
            )
        # ``projx`` invariant: every row must satisfy ||z|| <= 1 - 1e-5.
        norms = np.linalg.norm(self.coordinates, axis=1)
        if (norms > _POINCARE_MAX_NORM).any():
            max_norm = float(norms.max())
            n_violating = int((norms > _POINCARE_MAX_NORM).sum())
            raise ValueError(
                f"LatentVector: {n_violating} of {n} points violate the Poincare-ball "
                f"boundary invariant ||z|| <= {_POINCARE_MAX_NORM} "
                f"(max observed ||z|| = {max_norm:.6e}). Apply ``projx`` from "
                "``microflow.generative.manifold.numerics`` before constructing this concept."
            )
        return self

    @property
    def n_samples(self) -> int:
        return self.coordinates.shape[0]

    @property
    def dim(self) -> int:
        return self.coordinates.shape[1]

    @property
    def max_norm(self) -> float:
        r"""Maximum L2 norm across all stored points. Useful for sanity-checking
        how close the batch sits to the Poincare-ball boundary.
        """
        return float(np.linalg.norm(self.coordinates, axis=1).max())
