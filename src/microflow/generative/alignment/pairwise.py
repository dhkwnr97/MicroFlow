r"""Pairwise squared Poincare-distance loss for paired multi-modality data.

When paired samples exist (e.g., HMP2 IBDMDB baseline gives paired 16S
and shotgun for the same subject), the alignment loss has an additional
attractive term:

.. math::

    \\mathcal{L}_\\text{pair}(z^A, z^B)
    = \\frac{1}{N} \\sum_{i=1}^N d_{\\mathbb{B}}\\!\\bigl( z^A_i, z^B_i \\bigr)^2,

where :math:`d_{\\mathbb{B}}` is the hyperbolic distance on the Poincare ball
(see :func:`microflow.generative.manifold.ops.dist_poincare`). The squared form makes
the gradient smooth and well-behaved near zero.

The default weight :math:`\\lambda_\\text{pair} = 1.0` matches FINAL_04
section 3.4.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from microflow.generative.manifold.ops import dist_poincare

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = [
    "DEFAULT_PAIRWISE_WEIGHT",
    "pairwise_squared_poincare_distance",
]


DEFAULT_PAIRWISE_WEIGHT: Final[float] = 1.0
"""Default weight :math:`\\lambda_\\text{pair}` for the pairwise term."""


def pairwise_squared_poincare_distance(
    z_a: torch.Tensor,  # type: ignore[name-defined]
    z_b: torch.Tensor,  # type: ignore[name-defined]
) -> torch.Tensor:  # type: ignore[name-defined]
    """Mean squared hyperbolic distance for paired latent batches.

    Args:
        z_a: Modality-A points, shape ``(N, dim)``.
        z_b: Modality-B points, shape ``(N, dim)``. Must be the SAME ``N``
            and ``dim`` as ``z_a``; row ``i`` is paired with row ``i``.

    Returns:
        Scalar tensor; mean squared Poincare distance across the batch.

    Raises:
        ValueError: Shape mismatch between ``z_a`` and ``z_b``.
    """
    if z_a.shape != z_b.shape:
        raise ValueError(
            f"pairwise_squared_poincare_distance: shape mismatch "
            f"{tuple(z_a.shape)} vs {tuple(z_b.shape)}."
        )
    if z_a.dim() != 2:
        raise ValueError(f"Inputs must be 2D (N, dim); got {tuple(z_a.shape)}.")
    d = dist_poincare(z_a, z_b)  # shape (N,)
    return (d**2).mean()
