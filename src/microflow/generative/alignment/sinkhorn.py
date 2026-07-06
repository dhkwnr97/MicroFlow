r"""Sinkhorn-OT cross-modality alignment in tangent-at-origin coordinates.

Per v5_03 sections 3.2-3.4, the alignment loss is the entropy-regularized
Sinkhorn divergence between two minibatches of latent points, evaluated
in the tangent space at the origin (we apply ``logmap_0`` first and then
use a Euclidean cost).

.. math::

    S_\\varepsilon(\\mu, \\nu)
    = OT_\\varepsilon(\\mu, \\nu)
    - \\tfrac12 OT_\\varepsilon(\\mu, \\mu)
    - \\tfrac12 OT_\\varepsilon(\\nu, \\nu).

Subtracting the self-terms (the "debiased" Sinkhorn divergence of
Feydy et al. 2019) yields a positive-definite, divergence-like loss that
collapses to MMD as :math:`\\varepsilon \\to \\infty` and to plain OT as
:math:`\\varepsilon \\to 0`.

The tangent-at-origin approximation is a *first-order* approximation;
empirically the error is below 8.3 percent for points with
``||z|| < 0.5`` (Cooper 2025; v5_03 line 131) and the simplification
dramatically reduces the wall-clock cost of training. A reviewer that
demands the exact Riemannian Sinkhorn gets a 5-day supplementary - see
``paper2_latentflow/CLAUDE.md`` "Sinkhorn-OT alignment".

**v5 audit (I2) - blur vs epsilon convention.**
geomloss's ``SamplesLoss(blur=...)`` parameter is the *standard deviation*
of the entropic-regularization kernel, not the regularization strength
itself. The relationship to the conventional entropic-regularization
parameter :math:`\\varepsilon` is ``blur = sqrt(epsilon)``. Passing
``epsilon=0.05`` straight into geomloss's ``blur`` argument therefore
corresponds to :math:`\\varepsilon_{\\text{actual}} = \\text{blur}^2 = 0.0025`,
i.e. **20 times less** regularization than intended. The mass-transport
map becomes near-deterministic and the alignment loss is dominated by
discrete matching noise.

The fix is mechanical: derive ``blur`` from ``epsilon`` at every call site
rather than letting callers pass either one. We expose
``DEFAULT_SINKHORN_EPSILON = 0.05`` (the regularization-strength constant
from v5_03 line 131) and ``DEFAULT_SINKHORN_BLUR = sqrt(epsilon)``
(the *derived* value we hand to geomloss). The function signature accepts
``epsilon`` explicitly to keep callers honest.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "DEFAULT_SINKHORN_BLUR",
    "DEFAULT_SINKHORN_EPSILON",
    "DEFAULT_SINKHORN_WEIGHT",
    "sinkhorn_tangent_at_origin",
]


DEFAULT_SINKHORN_EPSILON: Final[float] = 0.05
r"""Entropic regularization strength :math:`\varepsilon` (v5_03 line 131)."""

DEFAULT_SINKHORN_BLUR: Final[float] = math.sqrt(DEFAULT_SINKHORN_EPSILON)
r"""Derived geomloss ``blur`` parameter (``= sqrt(epsilon) ~= 0.2236``).

NEVER replace this with a raw ``epsilon`` value; doing so silently shrinks
the effective regularization by a factor of 20 (see module docstring,
"v5 audit (I2)")."""

DEFAULT_SINKHORN_WEIGHT: Final[float] = 0.5
r"""Weight :math:`\lambda_\text{dist}` for the Sinkhorn term in the total loss."""


def sinkhorn_tangent_at_origin(
    z_a: torch.Tensor,  # type: ignore[name-defined]
    z_b: torch.Tensor,  # type: ignore[name-defined]
    *,
    epsilon: float = DEFAULT_SINKHORN_EPSILON,
    p: int = 2,
    scaling: float = 0.5,
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Compute the debiased Sinkhorn divergence between two Poincare-ball batches.

    Both batches are pulled back to the tangent space at origin via
    :func:`microflow.generative.manifold.ops.logmap_0`, then passed to ``geomloss``
    with a Euclidean cost. The geomloss ``blur`` argument is *derived* from
    ``epsilon`` here so callers cannot accidentally confuse the two
    conventions (see module docstring, "v5 audit (I2)").

    Args:
        z_a: Modality-A points on the Poincare ball, shape ``(n_a, dim)``.
        z_b: Modality-B points, shape ``(n_b, dim)``.
        epsilon: Entropic regularization strength :math:`\\varepsilon`
            (default 0.05 per v5_03 line 131). Smaller values approach
            unregularized OT and become numerically delicate; larger values
            relax toward MMD. The actual ``blur`` parameter handed to
            geomloss is ``sqrt(epsilon)``.
        p: Order of the cost (Lp distance). ``p = 2`` is the standard
            quadratic cost.
        scaling: geomloss ``scaling`` parameter (multi-scale convergence).
            Default 0.5; values closer to 1.0 are slower but more accurate.

    Returns:
        Scalar tensor (the divergence value).

    Raises:
        ImportError: ``geomloss`` is not installed; install the ``[train]``
            extra.
        ValueError: ``epsilon`` non-positive, or batches have different ``dim``.
    """
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be positive, got {epsilon}.")
    if z_a.shape[-1] != z_b.shape[-1]:
        raise ValueError(
            f"sinkhorn_tangent_at_origin: dim mismatch {z_a.shape[-1]} vs {z_b.shape[-1]}."
        )
    if z_a.dim() != 2 or z_b.dim() != 2:
        raise ValueError(
            "sinkhorn inputs must be 2D (batch, dim); got "
            f"{tuple(z_a.shape)} and {tuple(z_b.shape)}."
        )

    try:
        import geomloss
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.generative.alignment.sinkhorn requires geomloss; install with `[train]` extra."
        ) from exc

    from microflow.generative.manifold.ops import logmap_0

    # logmap_0 returns float64 on the Poincare-ball convention; geomloss
    # supports float64 (it converts internally if necessary).
    u_a = logmap_0(z_a)
    u_b = logmap_0(z_b)

    # geomloss `blur` = sqrt(epsilon). This is the entire point of the I2 fix.
    blur = math.sqrt(epsilon)

    sinkhorn = geomloss.SamplesLoss(
        loss="sinkhorn",
        p=p,
        blur=blur,
        scaling=scaling,
        debias=True,
        backend="online",
    )
    return sinkhorn(u_a, u_b)
