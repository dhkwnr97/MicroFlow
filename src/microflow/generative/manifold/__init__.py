"""Poincare-ball primitives for MicroFlow.

This module is the *only* place that touches :mod:`geoopt` directly. All
hyperbolic operations elsewhere in the package call into the wrappers
here so that the four mandatory numerical practices from FINAL_04 section
1.4 are enforced uniformly:

1. ``torch.float64`` for all manifold operations.
2. ``projx`` after every operation that produces a candidate point,
   enforcing ``||z|| <= 1 - 1e-5``.
3. ``RiemannianAdam`` from geoopt (never ``torch.optim.Adam``) for
   manifold parameters.
4. Riemannian gradient clipping at norm 1.0 *after* the egrad-to-rgrad
   conversion.

Submodules:
    poincare:  The shared :class:`PoincareBall` instance with c=1.
    ops:       Mobius operations + expmap/logmap with float64 enforcement.
    numerics:  Boundary projection, safe-expmap, gradient clipping.
    base:      Wrapped-normal base distribution at the origin (sigma=0.7).
    encoders:  Per-modality encoders (16S, shotgun, long-read) -> Poincare ball.

References:
    Ganea et al. 2018 - Hyperbolic Neural Networks.
    Nickel & Kiela 2017 - Poincare Embeddings.
    FINAL_04 section 1 - manifold-numerics blueprint.
"""

from __future__ import annotations

from microflow.generative.manifold.base import sample_wrapped_normal_at_origin
from microflow.generative.manifold.numerics import (
    POINCARE_BOUNDARY_EPS,
    POINCARE_CURVATURE,
    POINCARE_MAX_NORM,
    clip_riemannian_gradient,
    expmap_safe,
    logmap_safe,
    projx_safe,
)
from microflow.generative.manifold.ops import (
    dist_poincare,
    expmap_0,
    expmap_x,
    logmap_0,
    logmap_x,
    mobius_add,
    mobius_matvec,
    parallel_transport,
)
from microflow.generative.manifold.poincare import get_poincare_ball

__all__ = [
    "POINCARE_BOUNDARY_EPS",
    "POINCARE_CURVATURE",
    "POINCARE_MAX_NORM",
    "clip_riemannian_gradient",
    "dist_poincare",
    "expmap_0",
    "expmap_safe",
    "expmap_x",
    "get_poincare_ball",
    "logmap_0",
    "logmap_safe",
    "logmap_x",
    "mobius_add",
    "mobius_matvec",
    "parallel_transport",
    "projx_safe",
    "sample_wrapped_normal_at_origin",
]
