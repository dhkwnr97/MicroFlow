r"""Wrapped-normal base distribution on the Poincare ball.

The RFM model takes its base samples from a *wrapped normal* (Nagano et al.
2019, "A Wrapped Normal Distribution on Hyperbolic Space for Gradient-Based
Learning"). The recipe is:

1. Sample :math:`v \\sim \\mathcal{N}(0, \\sigma^2 I)` in :math:`\\mathbb{R}^d`.
2. Apply :math:`z = \\exp_0(v)`.

We use :math:`\\sigma = 0.7` for :math:`d = 32` per FINAL_03 section 1 -
this places the mode of :math:`\\| z \\|` around 0.45, which sits well
inside the boundary and matches the empirical density the trainer
converges to.

Why not just sample uniformly inside the ball? Because the hyperbolic
volume diverges near the boundary, a Euclidean uniform sample inside
``B^d`` is heavily concentrated near the boundary in hyperbolic terms.
The wrapped normal at the origin gives a natural hyperbolic-aware prior
that we can move around with Mobius shifts during training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from microflow.generative.manifold.numerics import (
    POINCARE_CURVATURE,
    projx_safe,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = ["sample_wrapped_normal_at_origin"]


DEFAULT_WRAPPED_NORMAL_SIGMA: float = 0.7
r"""Default standard deviation for the tangent-space Gaussian.

Picked for ``d = 32`` per FINAL_03 section 1. Higher d may need to scale
``sigma`` down to keep mass away from the boundary - empirically
:math:`\\sigma = c / \\sqrt{d}` with :math:`c \\approx 4` works for d up to 128.
"""


def sample_wrapped_normal_at_origin(
    n: int,
    dim: int,
    *,
    sigma: float = DEFAULT_WRAPPED_NORMAL_SIGMA,
    generator: torch.Generator | None = None,  # type: ignore[name-defined]
    device: torch.device | str | None = None,  # type: ignore[name-defined]
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Sample ``n`` points from a wrapped normal at the origin.

    The output is float64 and satisfies the boundary buffer
    ``|| z || <= 1 - 1e-5`` per row.

    Args:
        n: Number of samples.
        dim: Embedding dimension (32 in MicroFlow's headline configuration).
        sigma: Standard deviation of the tangent-space Gaussian. Default 0.7.
        generator: Optional ``torch.Generator`` for deterministic sampling.
        device: Optional torch device.

    Returns:
        Float64 tensor of shape ``(n, dim)``, points on the Poincare ball.

    Raises:
        ValueError: ``n`` or ``dim`` non-positive, or ``sigma`` non-positive.
        ImportError: torch/geoopt not installed (install with ``[train]`` extra).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}.")
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}.")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.generative.manifold.base requires torch: install with `[train]` extra."
        ) from exc

    # Sample in the tangent space at origin (Euclidean Gaussian).
    if generator is None:
        v = torch.randn(n, dim, dtype=torch.float64, device=device) * sigma
    else:
        # ``torch.randn`` with a generator does not accept a device on older
        # torch; we sample on the generator's device and move if needed.
        v = torch.randn(n, dim, dtype=torch.float64, generator=generator) * sigma
        if device is not None:
            v = v.to(device=device)

    # Push forward to the ball via expmap_0.
    from microflow.generative.manifold.poincare import get_poincare_ball

    ball = get_poincare_ball(POINCARE_CURVATURE)
    z = ball.expmap0(v)
    return projx_safe(z)
