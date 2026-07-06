r"""ODE integration on the Poincare ball, with classifier-free guidance.

Sampling from a trained RFM model proceeds by drawing :math:`z_0` from
the wrapped-normal base distribution and integrating the learned vector
field from :math:`t = 0` to :math:`t = 1`. We provide two integrators:

* :func:`integrate_euler` - first-order Riemannian Euler. Cheap and
  numerically robust; the right default for the headline experiments.
* :func:`integrate_rk4` - fourth-order Runge-Kutta in tangent-space
  coordinates at each step. Slower but more accurate; used for the
  Sweep-Hi-Quality table in the paper.

Classifier-free guidance follows Ho & Salimans 2022:

.. math::

    v_w(z, t, c) = (1 + w) \\, v_\\theta(z, t, c) - w \\, v_\\theta(z, t, \\varnothing),

where :math:`\\varnothing` is the NULL conditioning token. Per FINAL_03
section 1, ``w in {1.0, 1.5, 2.0}`` is swept at sampling; the default
``w = 1.5`` is the headline value.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from microflow.generative.manifold.numerics import expmap_safe, projx_safe

if TYPE_CHECKING:  # pragma: no cover
    import torch


__all__ = [
    "classifier_free_guidance",
    "integrate_euler",
    "integrate_rk4",
]


VelocityFn = Callable[["torch.Tensor", "torch.Tensor"], "torch.Tensor"]
"""``(z, t)`` -> tangent vector at z. Conditioning is captured by closure."""


# ---------------------------------------------------------------------------
# Classifier-free guidance
# ---------------------------------------------------------------------------


def classifier_free_guidance(
    v_cond: torch.Tensor,  # type: ignore[name-defined]
    v_uncond: torch.Tensor,  # type: ignore[name-defined]
    guidance_scale: float,
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Apply CFG mixing.

    .. math:: v_w = (1 + w) v_\\text{cond} - w \\, v_\\text{uncond}.

    Args:
        v_cond: Conditional vector-field output, shape ``(batch, dim)``.
        v_uncond: Unconditional vector-field output (NULL token applied),
            same shape.
        guidance_scale: ``w >= 0``. ``w = 0`` reduces to ``v_cond``.

    Returns:
        Mixed tangent vector, same shape.
    """
    if guidance_scale < 0.0:
        raise ValueError(f"guidance_scale must be non-negative, got {guidance_scale}.")
    if v_cond.shape != v_uncond.shape:
        raise ValueError(
            f"classifier_free_guidance: shape mismatch "
            f"{tuple(v_cond.shape)} vs {tuple(v_uncond.shape)}."
        )
    return (1.0 + guidance_scale) * v_cond - guidance_scale * v_uncond


# ---------------------------------------------------------------------------
# Riemannian Euler integrator
# ---------------------------------------------------------------------------


def integrate_euler(
    z0: torch.Tensor,  # type: ignore[name-defined]
    velocity_fn: VelocityFn,
    *,
    num_steps: int = 50,
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Integrate ``dot z = v(z, t)`` from t=0 to t=1 by Riemannian Euler.

    At each step the update is

    .. math::

        z_{k+1} = \\exp_{z_k}\\!\\bigl( \\Delta t \\cdot v(z_k, t_k) \\bigr).

    The boundary buffer is enforced by :func:`expmap_safe` after every
    step.

    Args:
        z0: Initial points on the Poincare ball, shape ``(batch, dim)``.
        velocity_fn: A callable ``(z, t) -> v_tangent_at_z`` (closure over
            the conditioning).
        num_steps: Number of Euler steps. Default 50 - empirically enough
            for the d=32 wrapped-normal -> data path; bump to 100 for the
            high-quality figures.

    Returns:
        Float64 tensor of shape ``(batch, dim)`` - the final integrated
        points :math:`z_1`.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    import torch as _torch

    z = projx_safe(z0)
    dt = 1.0 / num_steps
    batch = z.shape[0]
    for k in range(num_steps):
        t_scalar = (k + 0.5) * dt  # midpoint convention.
        t = _torch.full((batch,), t_scalar, dtype=_torch.float64, device=z.device)
        v = velocity_fn(z, t)
        z = expmap_safe(z, dt * v)
    return z


# ---------------------------------------------------------------------------
# Riemannian RK4 integrator
# ---------------------------------------------------------------------------


def integrate_rk4(
    z0: torch.Tensor,  # type: ignore[name-defined]
    velocity_fn: VelocityFn,
    *,
    num_steps: int = 50,
) -> torch.Tensor:  # type: ignore[name-defined]
    """Integrate ``dot z = v(z, t)`` by fourth-order Runge-Kutta.

    Because the manifold is curved, we implement RK4 in *tangent-space
    coordinates at the current iterate*: each substep proposes a tangent
    increment, and the linear RK4 combination is computed there before a
    single exponential map back to the ball. This is the standard
    "lift-RK4-then-retract" pattern used in geometric integrators.

    Each substep transports the prior tangent estimate to the new base
    point (via :func:`microflow.generative.manifold.ops.parallel_transport`) so
    the linear combination is well-defined.

    Args:
        z0: Initial points, shape ``(batch, dim)``.
        velocity_fn: ``(z, t) -> v_tangent_at_z``.
        num_steps: Number of macro RK4 steps. Default 50 (each step
            costs ~4 velocity evaluations).

    Returns:
        Float64 final points on the ball.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    import torch as _torch

    from microflow.generative.manifold.ops import parallel_transport

    z = projx_safe(z0)
    dt = 1.0 / num_steps
    batch = z.shape[0]

    def _t(scalar: float) -> torch.Tensor:  # type: ignore[name-defined]
        return _torch.full((batch,), scalar, dtype=_torch.float64, device=z.device)

    for k in range(num_steps):
        t0 = k * dt
        t_half = t0 + 0.5 * dt
        t1 = t0 + dt

        # k1 at current base z.
        k1 = velocity_fn(z, _t(t0))

        # k2: step half-way using k1, evaluate v, transport back to z.
        z2 = expmap_safe(z, (dt / 2.0) * k1)
        k2_at_z2 = velocity_fn(z2, _t(t_half))
        k2 = parallel_transport(z2, z, k2_at_z2)

        # k3: step half-way using k2 (now expressed at z), evaluate v, transport back.
        z3 = expmap_safe(z, (dt / 2.0) * k2)
        k3_at_z3 = velocity_fn(z3, _t(t_half))
        k3 = parallel_transport(z3, z, k3_at_z3)

        # k4: full step using k3.
        z4 = expmap_safe(z, dt * k3)
        k4_at_z4 = velocity_fn(z4, _t(t1))
        k4 = parallel_transport(z4, z, k4_at_z4)

        # RK4 combination in T_z M.
        increment = (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        z = expmap_safe(z, increment)

    return z
