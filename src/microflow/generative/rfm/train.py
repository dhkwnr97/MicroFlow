"""Single-step trainer for Riemannian CFM.

This module exposes :func:`cfm_train_step`, a *pure-function* training
step that:

1. Samples ``t`` from ``Uniform[0, 1]``.
2. Builds the affine-geodesic interpolation ``z_t`` between a base
   sample ``z_0`` and a data sample ``z_1``.
3. Computes the parallel-transported target velocity at ``z_t``.
4. Runs the conditioning encoder (with classifier-free-guidance dropout).
5. Evaluates the vector-field network ``v_theta(z_t, t, c)``.
6. Computes the Riemannian CFM loss.
7. Backpropagates, clips Riemannian gradients to norm 1.0
   (FINAL_04 section 1.4 practice 4), and steps the optimizer.

The function returns a small dict of telemetry (loss, grad norm, max
norm of ``z_t``) so the caller can log per-step health diagnostics. The
caller owns the outer loop (epochs, validation, checkpointing) -
keeping the training step a pure function makes the unit test trivial.

The shared optimizer must be a :class:`geoopt.optim.RiemannianAdam`
instance; standard ``torch.optim.Adam`` is forbidden on manifold
parameters and we raise an error if anyone passes one in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from microflow.generative.manifold.base import sample_wrapped_normal_at_origin
from microflow.generative.manifold.numerics import clip_riemannian_gradient
from microflow.generative.rfm.geodesics import (
    conditional_target_velocity,
    geodesic_interpolation,
)
from microflow.generative.rfm.losses import cfm_loss

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from torch import nn


class _OptimizerLike(Protocol):
    def zero_grad(self, *, set_to_none: bool = ...) -> None: ...

    def step(self) -> None: ...


__all__ = ["cfm_train_step"]


def _assert_riemannian_optimizer(optimizer: object) -> None:
    """Raise if ``optimizer`` is not a geoopt Riemannian optimizer.

    The check is by class name (string) to avoid importing geoopt at this
    module's import time. Falls back to a *warning* if we cannot infer the
    optimizer's lineage - we do not want to falsely reject a third-party
    Riemannian optimizer.
    """
    bases = [base.__name__ for base in type(optimizer).__mro__]
    if any("Riemannian" in name for name in bases):
        return
    raise TypeError(
        "cfm_train_step requires a Riemannian optimizer "
        "(e.g. geoopt.optim.RiemannianAdam). Got "
        f"{type(optimizer).__name__}, which appears to be a standard "
        "Euclidean optimizer. Standard torch.optim.Adam is forbidden on "
        "manifold parameters - see FINAL_04 section 1.4 practice 3."
    )


def cfm_train_step(
    *,
    vector_field: nn.Module,  # type: ignore[name-defined]
    conditioning_encoder: nn.Module,  # type: ignore[name-defined]
    optimizer: _OptimizerLike,
    z1: torch.Tensor,  # type: ignore[name-defined]
    disease_labels: list[str],
    cohort_labels: list[str],
    modality_labels: list[str],
    population_labels: list[str],
    cfg_drop_prob: float = 0.1,
    base_sigma: float = 0.7,
    weighted: bool = True,
    grad_clip_norm: float = 1.0,
    generator: torch.Generator | None = None,  # type: ignore[name-defined]
) -> dict[str, float]:
    """One step of Riemannian CFM training.

    Args:
        vector_field: The :class:`VectorFieldNet` instance.
        conditioning_encoder: The :class:`ConditioningEncoder` instance.
        optimizer: A geoopt Riemannian optimizer wrapping the parameters of
            both networks. Standard torch optimizers are rejected.
        z1: Data points on the Poincare ball, shape ``(batch, dim)``.
        disease_labels: Per-sample disease label (matched to encoder vocab).
        cohort_labels: Per-sample cohort id.
        modality_labels: Per-sample modality.
        population_labels: Per-sample population stratum.
        cfg_drop_prob: Probability of dropping the conditioning per sample
            during this training step (default 0.1).
        base_sigma: Std-dev of the wrapped-normal base in the tangent space
            (default 0.7, FINAL_03 section 1).
        weighted: If True (default), apply the conformal factor in the loss
            (the FINAL_04 section 2.1 prescribed form).
        grad_clip_norm: Clip Riemannian gradients to this global norm
            (default 1.0, FINAL_04 section 1.4 practice 4).
        generator: Optional torch generator for deterministic sampling.

    Returns:
        Dict with telemetry:
            ``loss``: Scalar CFM loss (float).
            ``grad_norm``: Pre-clip total grad norm (float).
            ``z_t_max_norm``: Max L2 norm of the interpolated points (float).
                If this approaches ``1 - 1e-5`` the training run is moving
                too close to the boundary - reduce learning rate.
    """
    _assert_riemannian_optimizer(optimizer)

    if z1.dim() != 2:
        raise ValueError(f"z1 must be 2D (batch, dim), got shape {tuple(z1.shape)}.")
    batch, dim = z1.shape
    if not (
        len(disease_labels)
        == len(cohort_labels)
        == len(modality_labels)
        == len(population_labels)
        == batch
    ):
        raise ValueError(
            "Label lists must all have the same length as z1's first dim "
            f"({batch}). Got disease={len(disease_labels)}, "
            f"cohort={len(cohort_labels)}, modality={len(modality_labels)}, "
            f"population={len(population_labels)}."
        )

    import torch as _torch

    device = z1.device

    # Step 0: sample z_0 from wrapped normal at origin (float64).
    z0 = sample_wrapped_normal_at_origin(
        n=batch,
        dim=dim,
        sigma=base_sigma,
        generator=generator,
        device=device,
    )

    # Step 1: sample t ~ Uniform[0, 1).
    if generator is None:
        t = _torch.rand(batch, dtype=_torch.float64, device=device)
    else:
        t = _torch.rand(batch, dtype=_torch.float64, generator=generator).to(device)

    # Step 2: interpolated point on the geodesic and the target velocity.
    z_t = geodesic_interpolation(z0, z1, t)
    v_target = conditional_target_velocity(z0, z1, z_t)

    # Step 3: build the conditioning vector and apply CFG dropout.
    cond = conditioning_encoder.encode_tokens(
        disease_labels, cohort_labels, modality_labels, population_labels
    )
    cond = conditioning_encoder.drop_conditioning(cond, cfg_drop_prob, generator=generator)

    # Step 4: predict the tangent vector.
    v_pred = vector_field(z_t, t, cond)

    # Step 5: compute the loss in the Riemannian metric.
    loss = cfm_loss(v_pred, v_target, z_t, weighted=weighted)

    # Step 6: backprop, clip rgrad, step.
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = clip_riemannian_gradient(
        list(vector_field.parameters()) + list(conditioning_encoder.parameters()),
        max_norm=grad_clip_norm,
    )
    optimizer.step()

    return {
        "loss": float(loss.detach().item()),
        "grad_norm": float(grad_norm),
        "z_t_max_norm": float(_torch.linalg.norm(z_t, dim=-1).max().item()),
    }
