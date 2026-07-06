r"""Conditional flow-matching loss in the Riemannian metric.

The CFM loss on the Poincare ball is

.. math::

    \\mathcal{L}_{\\mathrm{CFM}}(\\theta)
    = \\mathbb{E}_{t \\sim \\mathcal{U}[0,1],\\, z_0,\\, z_1,\\, c}
        \\left\\| v_\\theta(z_t, t, c) - u_t(z_t \\mid z_0, z_1) \\right\\|^2_{g_{z_t}}

where the Riemannian squared norm on the Poincare ball is

.. math::

    \\| w \\|^2_{g_z} = \\lambda_z^2 \\, \\| w \\|^2_E, \\qquad
    \\lambda_z = \\frac{2}{1 - \\| z \\|^2}.

The conformal factor :math:`\\lambda_z` blows up near the boundary, which is
*intentional* - it makes the loss insensitive to large Euclidean residuals
that correspond to small hyperbolic moves near the boundary. The
boundary-buffer invariant (``projx``) keeps :math:`\\lambda_z` finite.

The function below returns a *scalar* loss averaged over the batch, with
optional per-sample weights for class-balanced training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = ["cfm_loss", "riemannian_squared_norm"]


def riemannian_squared_norm(
    z: torch.Tensor,  # type: ignore[name-defined]
    w: torch.Tensor,  # type: ignore[name-defined]
    *,
    weighted: bool = True,
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Squared Riemannian norm of tangent vector ``w`` at base point ``z``.

    For the Poincare ball with curvature 1:

    .. math::

        \\| w \\|^2_{g_z} = \\left( \\frac{2}{1 - \\| z \\|^2} \\right)^2 \\| w \\|^2_E.

    Args:
        z: Base points, shape ``(batch, dim)``.
        w: Tangent vectors at ``z``, shape ``(batch, dim)``.
        weighted: If True, multiply by the conformal factor (the
            mathematically correct Riemannian norm). If False, return the
            plain Euclidean squared norm - useful for ablations and
            sanity checks.

    Returns:
        Float64 tensor of shape ``(batch,)`` with one squared norm per sample.
    """
    import torch as _torch

    z64 = z.to(dtype=_torch.float64)
    w64 = w.to(dtype=_torch.float64)
    euclidean_sq = (w64**2).sum(dim=-1)
    if not weighted:
        return euclidean_sq
    # Conformal factor lambda_z = 2 / (1 - ||z||^2). The boundary buffer
    # keeps the denominator >= 2*eps - 1e-10, so this is always finite.
    z_norm_sq = (z64**2).sum(dim=-1)
    denom = _torch.clamp(1.0 - z_norm_sq, min=1e-10)
    lambda_z_sq = (2.0 / denom) ** 2
    return lambda_z_sq * euclidean_sq


def cfm_loss(
    v_pred: torch.Tensor,  # type: ignore[name-defined]
    v_target: torch.Tensor,  # type: ignore[name-defined]
    z_t: torch.Tensor,  # type: ignore[name-defined]
    *,
    weighted: bool = True,
    sample_weights: torch.Tensor | None = None,  # type: ignore[name-defined]
) -> torch.Tensor:  # type: ignore[name-defined]
    r"""Compute the Riemannian CFM loss.

    Args:
        v_pred: Predicted tangent vectors at ``z_t``, shape ``(batch, dim)``.
        v_target: Target tangent vectors at ``z_t``, shape ``(batch, dim)``.
        z_t: Base points, shape ``(batch, dim)``.
        weighted: If True (default), apply the conformal factor (Riemannian
            metric). FINAL_04 section 2.1 prescribes this.
        sample_weights: Optional per-sample weights for class-balanced
            training. Shape ``(batch,)``. If provided, the per-sample
            squared norms are multiplied by the weights before averaging.

    Returns:
        Scalar tensor (the batch-averaged loss).
    """
    if v_pred.shape != v_target.shape:
        raise ValueError(
            f"cfm_loss: v_pred shape {tuple(v_pred.shape)} != "
            f"v_target shape {tuple(v_target.shape)}."
        )
    if v_pred.shape != z_t.shape:
        raise ValueError(
            f"cfm_loss: v_pred shape {tuple(v_pred.shape)} != z_t shape {tuple(z_t.shape)}."
        )

    diff = v_pred - v_target
    per_sample_sq = riemannian_squared_norm(z_t, diff, weighted=weighted)

    if sample_weights is None:
        return per_sample_sq.mean()

    import torch as _torch

    weights = sample_weights.to(dtype=_torch.float64)
    if weights.shape != per_sample_sq.shape:
        raise ValueError(
            f"cfm_loss: sample_weights shape {tuple(weights.shape)} != "
            f"per_sample shape {tuple(per_sample_sq.shape)}."
        )
    if (weights < 0.0).any():
        raise ValueError("cfm_loss: sample_weights must be non-negative.")
    total_weight = weights.sum()
    if float(total_weight.item()) <= 0.0:
        raise ValueError("cfm_loss: sample_weights sum to zero.")
    return (per_sample_sq * weights).sum() / total_weight
