r"""Conditional probability path and target velocity on the Poincare ball.

The Riemannian Conditional Flow Matching recipe uses an *affine* geodesic
between a base sample :math:`z_0` and a data sample :math:`z_1`:

.. math::

    z_t = \\exp_{z_0}\\!\\bigl( t \\, \\log_{z_0}(z_1) \\bigr),
    \\qquad t \\in [0, 1].

The corresponding conditional vector field
:math:`u_t(z_t \\mid z_0, z_1) = \\dot{z}_t` evaluates to the parallel
transport of :math:`\\log_{z_0}(z_1)` from the tangent space at
:math:`z_0` to the tangent space at :math:`z_t`:

.. math::

    u_t(z_t \\mid z_0, z_1)
    = \\operatorname{PT}_{z_0 \\to z_t}\\!\\bigl( \\log_{z_0}(z_1) \\bigr).

This is the regression target the vector-field network must match.

The two helpers in this module are wrappers around the manifold-layer
primitives - they exist so trainer code can read like the math.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from microflow.generative.manifold.ops import (
    expmap_x,
    logmap_x,
    parallel_transport,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "conditional_target_velocity",
    "geodesic_interpolation",
]


def geodesic_interpolation(
    z0: torch.Tensor,  # type: ignore[name-defined]
    z1: torch.Tensor,  # type: ignore[name-defined]
    t: torch.Tensor,  # type: ignore[name-defined]
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Compute the affine geodesic point :math:`z_t = \\exp_{z_0}(t \\log_{z_0}(z_1))`.

    Args:
        z0: Base-sample points, shape ``(batch, dim)``.
        z1: Target (data) points, shape ``(batch, dim)``.
        t: Time values in ``[0, 1]``, shape ``(batch,)`` or ``(batch, 1)``.

    Returns:
        Interpolated points on the Poincare ball, shape ``(batch, dim)``,
        with the boundary buffer enforced (float64).
    """
    if t.dim() == 1:
        t = t.unsqueeze(-1)
    v = logmap_x(z0, z1)  # tangent vector at z_0 pointing to z_1
    return expmap_x(z0, t.to(v.dtype) * v)


def conditional_target_velocity(
    z0: torch.Tensor,  # type: ignore[name-defined]
    z1: torch.Tensor,  # type: ignore[name-defined]
    z_t: torch.Tensor,  # type: ignore[name-defined]
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Compute :math:`u_t(z_t \\mid z_0, z_1) = \\mathrm{PT}_{z_0 \\to z_t}(\\log_{z_0}(z_1))`.

    Args:
        z0: Base-sample points, shape ``(batch, dim)``.
        z1: Target (data) points, shape ``(batch, dim)``.
        z_t: Interpolated points on the geodesic at time t,
            shape ``(batch, dim)``.

    Returns:
        Target tangent vectors at ``z_t``, shape ``(batch, dim)``, float64.
    """
    v0 = logmap_x(z0, z1)  # tangent at z_0
    return parallel_transport(z0, z_t, v0)
