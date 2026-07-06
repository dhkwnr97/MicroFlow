"""The shared Poincare-ball instance.

We use :class:`geoopt.PoincareBallExact` (rather than ``PoincareBall``) and
fix the curvature at :math:`c = 1` per FINAL_03 section 1. ``Exact`` gives
the analytic exponential map (no retraction approximation), which matters
for the Riemannian Conditional Flow Matching loss because the target
velocity is computed via a logmap that the integrator must invert exactly.

The single instance is constructed lazily inside :func:`get_poincare_ball`
so that importing :mod:`microflow.generative.manifold` does not eagerly require torch
or geoopt for users of the basic CPU-only path.

Reference:
    Skopek et al. 2020 - Mixed-curvature Variational Autoencoders. Discusses
    the practical advantages of the exact exponential map for fp64 training.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    import geoopt

__all__ = ["get_poincare_ball"]


@lru_cache(maxsize=1)
def get_poincare_ball(curvature: float = 1.0) -> geoopt.PoincareBallExact:  # type: ignore[name-defined]
    """Return the shared :class:`geoopt.PoincareBallExact` instance.

    Memoized so every caller gets the same object (geoopt stores curvature
    as a buffer that participates in autograd if learnable; we want a single
    non-learnable buffer across the whole pipeline).

    Args:
        curvature: Negative-curvature parameter ``c``. Default 1.0; MicroFlow
            uses ``c = 1`` throughout (FINAL_03 section 1).

    Returns:
        The shared :class:`geoopt.PoincareBallExact`.

    Raises:
        ImportError: If geoopt is not installed. Install the ``[train]``
            extra: ``uv pip install 'microflow[train]'``.
    """
    try:
        import geoopt
    except ImportError as exc:  # pragma: no cover - exercised in basic env
        raise ImportError(
            "microflow.generative.manifold requires the 'train' extra: "
            "install with `uv pip install 'microflow[train]'`."
        ) from exc

    if curvature <= 0.0:
        raise ValueError(f"PoincareBall curvature must be strictly positive, got {curvature}.")
    return geoopt.PoincareBallExact(c=curvature, learnable=False)
