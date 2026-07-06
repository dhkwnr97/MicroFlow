r"""Mobius and exponential/logarithmic operations on the Poincare ball.

Thin wrappers around :mod:`geoopt` that enforce two things:

* Float64 inputs (see FINAL_04 section 1.4 practice 1).
* Post-operation projection (see :func:`microflow.generative.manifold.numerics.projx_safe`).

Every function returns a float64 tensor satisfying the boundary bound.

Why duplicate ``geoopt``'s API rather than re-export it? Because callers
in higher-level modules should *never* have to remember to apply
``projx`` themselves - the wrapper does it. This is the discipline that
prevents the "NaN after 432 iterations" failure mode that motivated
section 1.4 of FINAL_04.

Mathematical references:
    Mobius operations: Ungar 2008 - "Analytic Hyperbolic Geometry and
    Albert Einstein's Special Theory of Relativity".
    Exponential/log on Poincare ball: Ganea et al. 2018 - "Hyperbolic
    Neural Networks", appendix A.

Notation: ``x``, ``y`` are points on the ball; ``v`` is a tangent vector
at ``x``. Curvature ``c`` is the negative-curvature parameter (we use
``c = 1`` throughout MicroFlow).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from microflow.generative.manifold.numerics import (
    POINCARE_CURVATURE,
    projx_safe,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "dist_poincare",
    "expmap_0",
    "expmap_x",
    "logmap_0",
    "logmap_x",
    "mobius_add",
    "mobius_matvec",
    "parallel_transport",
]


def _to_f64(t: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    import torch as _torch

    return t.to(dtype=_torch.float64)


# ---------------------------------------------------------------------------
# Mobius operations
# ---------------------------------------------------------------------------


def mobius_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Mobius addition :math:`x \\oplus_c y`.

    Closed-form (c=1):

    .. math::

        x \\oplus y = \\frac{(1 + 2 \\langle x, y \\rangle + \\| y \\|^2) x
                              + (1 - \\| x \\|^2) y}
                             {1 + 2 \\langle x, y \\rangle
                              + \\| x \\|^2 \\| y \\|^2}.

    Args:
        x, y: Points on the ball, shape ``(..., d)``.

    Returns:
        Float64 tensor in the ball, with the boundary buffer enforced.
    """
    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    z = ball.mobius_add(_to_f64(x), _to_f64(y))
    return projx_safe(z)


def mobius_matvec(matrix: torch.Tensor, x: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Mobius matrix-vector multiplication :math:`M \\otimes_c x`.

    Defined as :math:`\\exp_0(M \\log_0(x))` for c=1, i.e., logmap to the
    tangent space at origin, apply the Euclidean matrix, expmap back.
    Equivalent to the Ganea et al. 2018 hyperbolic linear layer (without
    bias).

    Args:
        matrix: Euclidean matrix of shape ``(d_out, d_in)``.
        x: Points on the ball, shape ``(..., d_in)``.

    Returns:
        Float64 tensor of shape ``(..., d_out)`` in the ball.
    """
    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    y = ball.mobius_matvec(_to_f64(matrix), _to_f64(x))
    return projx_safe(y)


# ---------------------------------------------------------------------------
# Exponential and logarithmic maps
# ---------------------------------------------------------------------------


def expmap_0(v: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Exponential map at the origin: :math:`\\exp_0(v) = \\tanh(\\| v \\|) v / \\| v \\|`.

    Args:
        v: Tangent vector at origin, shape ``(..., d)``.

    Returns:
        Point on the ball, float64, satisfying the boundary buffer.
    """
    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    y = ball.expmap0(_to_f64(v))
    return projx_safe(y)


def logmap_0(y: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Logarithmic map at the origin.

    Inverse of :func:`expmap_0`. Returns the tangent vector at the origin
    that lands at ``y``.

    Args:
        y: Point on the ball, shape ``(..., d)``.

    Returns:
        Tangent vector at origin, float64.
    """
    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    return ball.logmap0(_to_f64(y))


def expmap_x(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Exponential map at general base point ``x``.

    See :func:`microflow.generative.manifold.numerics.expmap_safe` for the safety
    contract. This is a public alias kept for symmetry with :func:`expmap_0`.
    """
    from microflow.generative.manifold.numerics import expmap_safe

    return expmap_safe(x, v)


def logmap_x(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Logarithmic map at general base point ``x``.

    See :func:`microflow.generative.manifold.numerics.logmap_safe`. Public alias.
    """
    from microflow.generative.manifold.numerics import logmap_safe

    return logmap_safe(x, y)


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------


def dist_poincare(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Hyperbolic distance between two points on the Poincare ball.

    Closed-form (c=1):

    .. math::

        d(x, y) = \\operatorname{arcosh}\\!\\left(
            1 + 2 \\frac{\\| x - y \\|^2}{(1 - \\| x \\|^2)(1 - \\| y \\|^2)}
        \\right).

    Numerically delicate near the boundary - that is why ``projx`` is
    enforced everywhere.

    Args:
        x, y: Points on the ball, shape ``(..., d)``.

    Returns:
        Float64 tensor of distances, shape ``(...,)``.
    """
    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    return ball.dist(_to_f64(x), _to_f64(y))


# ---------------------------------------------------------------------------
# Parallel transport
# ---------------------------------------------------------------------------


def parallel_transport(
    x: torch.Tensor,  # type: ignore[name-defined]
    y: torch.Tensor,  # type: ignore[name-defined]
    v: torch.Tensor,  # type: ignore[name-defined]
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Parallel-transport ``v`` from the tangent space at ``x`` to that at ``y``.

    The Riemannian Conditional Flow Matching target velocity is computed
    by parallel-transporting a logmap. This is the same operation
    ``geoopt`` calls ``transp`` (no projection needed - tangent vectors
    are Euclidean in the chart we use).

    Args:
        x: Source point, shape ``(..., d)``.
        y: Target point, shape ``(..., d)``.
        v: Tangent vector at ``x``, shape ``(..., d)``.

    Returns:
        Tangent vector at ``y``, float64.
    """
    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    return ball.transp(_to_f64(x), _to_f64(y), _to_f64(v))
