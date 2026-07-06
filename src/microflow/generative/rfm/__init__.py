r"""Riemannian Conditional Flow Matching on the Poincare ball.

This package implements the core research contribution of MicroFlow.
Following Chen & Lipman 2024 ("Flow Matching on General Geometries"), we
train a vector-field network :math:`v_\\theta(z, t, c)` to match the
target velocity along geodesic conditional probability paths between a
wrapped-normal base sample :math:`z_0` and a data sample :math:`z_1`.
The training loss is the squared Riemannian norm of the velocity
residual averaged over time and conditioning:

.. math::

    \\mathcal{L}_{\\mathrm{CFM}} = \\mathbb{E}_{t, z_0, z_1, c}
        \\left[
            \\big\\| v_\\theta(z_t, t, c) - u_t(z_t \\mid z_0, z_1) \\big\\|^2_{g_{z_t}}
        \\right]

with :math:`z_t = \\exp_{z_0}\\bigl(t \\log_{z_0}(z_1)\\bigr)` (affine geodesic)
and :math:`u_t = \\mathrm{PT}_{z_0 \\to z_t}\\bigl(\\log_{z_0}(z_1)\\bigr)`
(parallel-transported logmap).

Submodules:
    model:     Vector-field MLP + conditioning encoder.
    geodesics: Conditional probability path + target velocity.
    losses:    CFM loss in the Riemannian metric.
    sampler:   ODE integration with classifier-free guidance.
    train:     Training loop with RiemannianAdam + grad clipping.
"""

from __future__ import annotations

from microflow.generative.rfm.geodesics import (
    conditional_target_velocity,
    geodesic_interpolation,
)
from microflow.generative.rfm.losses import cfm_loss
from microflow.generative.rfm.model import (
    DEFAULT_COND_DIM,
    DEFAULT_HIDDEN_WIDTH,
    DEFAULT_NUM_LAYERS,
    ConditioningEncoder,
    VectorFieldNet,
)
from microflow.generative.rfm.sampler import (
    classifier_free_guidance,
    integrate_euler,
    integrate_rk4,
)
from microflow.generative.rfm.train import (
    cfm_train_step,
)

__all__ = [
    "DEFAULT_COND_DIM",
    "DEFAULT_HIDDEN_WIDTH",
    "DEFAULT_NUM_LAYERS",
    "ConditioningEncoder",
    "VectorFieldNet",
    "cfm_loss",
    "cfm_train_step",
    "classifier_free_guidance",
    "conditional_target_velocity",
    "geodesic_interpolation",
    "integrate_euler",
    "integrate_rk4",
]
