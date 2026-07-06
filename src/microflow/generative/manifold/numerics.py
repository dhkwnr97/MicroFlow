r"""Numerical-stability guards for the Poincare ball.

This module encapsulates the four mandatory practices from FINAL_04
section 1.4. Every Riemannian operation in MicroFlow goes through one of
these functions (or trusts a downstream library, like ``geoopt``, that
already applies them).

The four practices, in order:

1. **Float64 on the manifold.** ``project_dtype`` promotes any incoming
   tensor to ``torch.float64``. Float32 around the boundary accumulates
   ~1e-4 of error per Mobius operation - enough to break the
   inside-ball invariant within tens of training steps.

2. **`projx` after every operation.** Enforces ``||z||_2 <= 1 - 1e-5``.
   :func:`projx_safe` is the single source of truth - higher-level code
   never re-implements this clamp.

3. **`RiemannianAdam` only.** Standard ``torch.optim.Adam`` is forbidden
   on manifold parameters because it does not perform the
   egrad-to-rgrad conversion. The trainer in :mod:`microflow.generative.rfm.train`
   enforces this; this module provides
   :func:`clip_riemannian_gradient` as the post-conversion clip helper.

4. **Riemannian gradient clipping at norm 1.0.** Applied AFTER the
   egrad-to-rgrad conversion (otherwise the clip happens in the wrong
   inner product). :func:`clip_riemannian_gradient` implements this.

The boundary buffer ``POINCARE_BOUNDARY_EPS = 1e-5`` is the same value
used by ``microflow.concepts.learning.LatentVector``, by design - they
form a single coherent invariant from training all the way to the
report.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover
    import torch

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------


POINCARE_CURVATURE: Final[float] = 1.0
"""Negative-curvature parameter c. MicroFlow uses c=1 throughout."""

POINCARE_BOUNDARY_EPS: Final[float] = 1e-5
"""Distance kept between any computed point and the unit-ball boundary."""

POINCARE_MAX_NORM: Final[float] = 1.0 - POINCARE_BOUNDARY_EPS
"""Maximum allowed L2 norm for a point on the (unit) Poincare ball."""


_MIN_DIVISOR: Final[float] = 1e-15
"""Numerator/denominator clamp used to keep ratios finite."""


__all__ = [
    "POINCARE_BOUNDARY_EPS",
    "POINCARE_CURVATURE",
    "POINCARE_MAX_NORM",
    "clip_riemannian_gradient",
    "expmap_safe",
    "logmap_safe",
    "projx_safe",
]


# ---------------------------------------------------------------------------
# projx_safe
# ---------------------------------------------------------------------------


def projx_safe(z: torch.Tensor) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Project ``z`` into the open ball with the MicroFlow boundary buffer.

    Implementation:
        Compute the L2 norm of each row; for any row whose norm exceeds
        ``1 - eps``, scale the row down by ``(1 - eps) / norm``. Other
        rows are returned unchanged. The output is guaranteed to satisfy
        ``||z_out||_2 <= 1 - eps`` element-wise.

    Args:
        z: Tensor of shape ``(..., d)``. Promoted to float64.

    Returns:
        Float64 tensor of the same shape, satisfying the boundary bound.

    Notes:
        We use ``torch.where`` rather than ``geoopt``'s ``proj_`` because
        the geoopt default uses an epsilon of 1e-5 *per coordinate* (a
        weaker bound). Our explicit per-row scaling matches the bound
        used by ``microflow.concepts.learning.LatentVector``.
    """
    import torch as _torch

    z64 = z.to(dtype=_torch.float64)
    norms = _torch.linalg.norm(z64, dim=-1, keepdim=True)
    # Avoid division by zero for the (rare) all-zero row.
    safe_norms = _torch.clamp(norms, min=_MIN_DIVISOR)
    factor = _torch.where(
        norms > POINCARE_MAX_NORM,
        POINCARE_MAX_NORM / safe_norms,
        _torch.ones_like(norms),
    )
    return z64 * factor


# ---------------------------------------------------------------------------
# Exponential / logarithmic maps with safety wrappers
# ---------------------------------------------------------------------------


def expmap_safe(
    x: torch.Tensor,  # type: ignore[name-defined]
    v: torch.Tensor,  # type: ignore[name-defined]
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Exponential map at ``x`` with float64 + post-projection.

    Computes :math:`\\exp_x(v) \\in \\mathbb{B}^d` and immediately projects the
    output back inside the ball via :func:`projx_safe`. This is the only
    public ``expmap`` callers should use in MicroFlow; the raw geoopt
    ``expmap`` is allowed inside this module but discouraged elsewhere.

    Args:
        x: Base point on the ball, shape ``(..., d)``.
        v: Tangent vector at ``x``, same shape as ``x``.

    Returns:
        ``exp_x(v)``, float64, ``||.|| <= 1 - eps`` per row.
    """
    import torch as _torch

    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    x64 = x.to(dtype=_torch.float64)
    v64 = v.to(dtype=_torch.float64)
    y = ball.expmap(x64, v64)
    return projx_safe(y)


def logmap_safe(
    x: torch.Tensor,  # type: ignore[name-defined]
    y: torch.Tensor,  # type: ignore[name-defined]
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Logarithmic map at ``x`` of ``y`` in float64.

    Computes :math:`\\log_x(y)` in the tangent space at ``x``. Inputs are
    promoted to float64; outputs remain in the tangent space (Euclidean,
    no projection needed).

    Args:
        x: Base point on the ball, shape ``(..., d)``.
        y: Target point on the ball, shape ``(..., d)``.

    Returns:
        Tangent vector at ``x``, float64.
    """
    import torch as _torch

    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    x64 = x.to(dtype=_torch.float64)
    y64 = y.to(dtype=_torch.float64)
    return ball.logmap(x64, y64)


# ---------------------------------------------------------------------------
# Riemannian gradient clipping
# ---------------------------------------------------------------------------


def clip_riemannian_gradient(
    parameters: list[torch.Tensor] | torch.Tensor,  # type: ignore[name-defined]
    max_norm: float = 1.0,
) -> float:
    r"""Clip Riemannian gradients in-place after the egrad-to-rgrad conversion.

    PyTorch's ``torch.nn.utils.clip_grad_norm_`` operates on Euclidean
    gradients. For parameters that live on the Poincare ball, the relevant
    inner product is the Riemannian one, and the gradient stored in
    ``param.grad`` is already in Riemannian form *after* RiemannianAdam
    has computed its update direction. So we apply the same global-norm
    clip semantics here, with the understanding that the underlying
    storage is the rgrad.

    This is FINAL_04 section 1.4 practice number 4.

    Args:
        parameters: Single tensor or iterable of tensors whose ``.grad``
            attributes should be clipped.
        max_norm: Clip threshold (default 1.0).

    Returns:
        The total norm of the gradients before clipping (useful for
        logging gradient explosions).
    """
    import torch as _torch

    if isinstance(parameters, _torch.Tensor):
        params_list = [parameters]
    else:
        params_list = list(parameters)

    grads = [p.grad for p in params_list if p.grad is not None]
    if not grads:
        return 0.0

    device = grads[0].device
    total_norm = _torch.norm(
        _torch.stack([_torch.norm(g.detach(), 2.0).to(device) for g in grads]),
        2.0,
    )
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for g in grads:
            g.detach().mul_(clip_coef)
    return float(total_norm.item())
