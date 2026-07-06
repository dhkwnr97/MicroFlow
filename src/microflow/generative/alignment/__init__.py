"""Cross-modality alignment loss terms.

Two loss terms:

* :func:`sinkhorn_tangent_at_origin` - Sinkhorn-OT divergence between
  two modality batches, computed in the tangent space at origin. Per
  FINAL_04 section 3.2, this is a first-order accurate approximation
  that absorbs residual curvature into the entropic regularization;
  Cooper 2025 validates the < 5% error bound for ``|| z || < 0.5``.
* :func:`pairwise_squared_poincare_distance` - mean squared hyperbolic
  distance for paired samples from two modalities. Used when explicit
  pairing exists (e.g., paired 16S + shotgun data from HMP2).

Default weights (FINAL_04 section 3.4):
    lambda_dist = 0.5  (Sinkhorn)
    lambda_pair = 1.0  (pairwise)
"""

from __future__ import annotations

from microflow.generative.alignment.pairwise import (
    DEFAULT_PAIRWISE_WEIGHT,
    pairwise_squared_poincare_distance,
)
from microflow.generative.alignment.sinkhorn import (
    DEFAULT_SINKHORN_BLUR,
    DEFAULT_SINKHORN_WEIGHT,
    sinkhorn_tangent_at_origin,
)

__all__ = [
    "DEFAULT_PAIRWISE_WEIGHT",
    "DEFAULT_SINKHORN_BLUR",
    "DEFAULT_SINKHORN_WEIGHT",
    "pairwise_squared_poincare_distance",
    "sinkhorn_tangent_at_origin",
]
