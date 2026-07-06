r"""Hierarchical Bayesian effect-size posterior for RFM augmentation.

Setup. We run the downstream classifier with and without RFM-augmented
training data on each of ``K`` cohorts (under leave-one-cohort-out CV).
For cohort ``k`` we observe :math:`\\Delta_k`, the *change* in AUPRC (or
AUROC) between the augmented and non-augmented model. The hierarchical
Bayesian model is:

.. math::

    \\Delta_k \\mid \\mu_\\Delta, \\tau &\\sim \\mathcal{N}(\\mu_\\Delta, \\tau^2) \\\\
    \\mu_\\Delta &\\sim \\mathcal{N}(0, 0.05^2) \\\\
    \\tau &\\sim \\text{Half-Normal}(0.05).

The **0.05** scale on both priors is the corrected value from
FINAL_AUDIT section E3 (earlier draft used 0.5/0.5, which was wrong
for the AUPRC scale - AUPRC differences typically live in the
hundredths). Sensitivity analyses should perturb the prior scale by a
factor of 2x, *not* 10x.

The posterior :math:`p(\\mu_\\Delta \\mid \\Delta_{1:K})` gives a principled,
prior-shrunk estimate of the augmentation effect along with credible
intervals. The marginal posterior of :math:`\\tau` is the
between-cohort heterogeneity.

Implementation uses :mod:`numpyro` for the NUTS sampler. The
:func:`fit_augmentation_effect` helper returns a small dataclass with
the posterior summary (mean, std, credible intervals).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

# ====================== TYPE CHECKING IMPORTS ======================
if TYPE_CHECKING:
    import numpy as np
# ===================================================================

__all__ = [
    "DEFAULT_MU_PRIOR_SCALE",
    "DEFAULT_TAU_PRIOR_SCALE",
    "AugmentationEffectPosterior",
    "fit_augmentation_effect",
]


DEFAULT_MU_PRIOR_SCALE: Final[float] = 0.05
"""Std-dev of N(0, *) prior on the population-level effect ``mu_delta``."""

DEFAULT_TAU_PRIOR_SCALE: Final[float] = 0.05
"""Scale of HalfNormal(*) prior on the between-cohort std-dev ``tau``."""


@dataclass(frozen=True)
class AugmentationEffectPosterior:
    r"""Summary of the posterior over the population-level effect.

    Attributes:
        mu_mean, mu_std: Posterior mean and std of ``mu_delta``.
        mu_credible_interval: ``(lo, hi)`` 95-percent equal-tail interval.
        tau_mean, tau_std: Posterior mean and std of ``tau``.
        prob_positive: Posterior probability that ``mu_delta > 0``
            (one-sided 'augmentation helps' probability).
        n_cohorts: Number of cohort-level data points used.
        n_samples_posterior: Number of MCMC posterior samples.
    """

    mu_mean: float
    mu_std: float
    mu_credible_interval: tuple[float, float]
    tau_mean: float
    tau_std: float
    prob_positive: float
    n_cohorts: int
    n_samples_posterior: int


def fit_augmentation_effect(
    delta_per_cohort: np.ndarray,
    *,
    mu_prior_scale: float = DEFAULT_MU_PRIOR_SCALE,
    tau_prior_scale: float = DEFAULT_TAU_PRIOR_SCALE,
    num_warmup: int = 1000,
    num_samples: int = 2000,
    seed: int = 20260514,
) -> AugmentationEffectPosterior:
    r"""Fit the hierarchical model with NUTS and summarize the posterior.

    Args:
        delta_per_cohort: ``(K,)`` array of per-cohort effect sizes
            (e.g., ``AUPRC_augmented - AUPRC_baseline`` per cohort).
        mu_prior_scale: Std-dev of N(0, *) prior on ``mu_delta``. Default
            0.05 per FINAL_AUDIT section E3. Sensitivity: perturb by 2x
            at most, *not* 10x (which would put non-trivial mass on
            implausibly large effect sizes).
        tau_prior_scale: Scale of HalfNormal(*) prior on ``tau``. Default
            0.05.
        num_warmup: NUTS warmup samples (default 1000).
        num_samples: NUTS post-warmup samples (default 2000).
        seed: PRNG seed for reproducibility.

    Returns:
        An :class:`AugmentationEffectPosterior` with the posterior summary.

    Raises:
        ImportError: numpyro is not installed; install the ``[train]`` extra.
        ValueError: ``delta_per_cohort`` is empty or non-finite, or
            scales are non-positive.
    """
    if mu_prior_scale <= 0.0 or tau_prior_scale <= 0.0:
        raise ValueError("fit_augmentation_effect: prior scales must be positive.")
    if delta_per_cohort.ndim != 1:
        raise ValueError(f"delta_per_cohort must be 1D, got shape {delta_per_cohort.shape}.")
    if delta_per_cohort.size < 2:
        raise ValueError(
            f"fit_augmentation_effect needs at least 2 cohorts, got {delta_per_cohort.size}."
        )
    if not np.isfinite(delta_per_cohort).all():
        raise ValueError("delta_per_cohort must contain only finite values.")

    try:
        import jax
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist
        from numpyro.infer import MCMC, NUTS
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.downstream.bayes_effect requires numpyro + jax; "
            "install with `uv pip install 'microflow[train]'`."
        ) from exc

    delta_arr = jnp.asarray(np.asarray(delta_per_cohort, dtype=np.float64))

    def model(delta: jnp.ndarray) -> None:
        # Population-level effect with the corrected 0.05 scale.
        mu_delta = numpyro.sample("mu_delta", dist.Normal(0.0, mu_prior_scale))
        tau = numpyro.sample("tau", dist.HalfNormal(tau_prior_scale))
        # Per-cohort likelihood.
        with numpyro.plate("cohorts", delta.shape[0]):
            numpyro.sample("delta_obs", dist.Normal(mu_delta, tau), obs=delta)

    nuts = NUTS(model)
    mcmc = MCMC(nuts, num_warmup=num_warmup, num_samples=num_samples, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), delta=delta_arr)
    samples = mcmc.get_samples()
    mu_samples = np.asarray(samples["mu_delta"], dtype=np.float64)
    tau_samples = np.asarray(samples["tau"], dtype=np.float64)

    return AugmentationEffectPosterior(
        mu_mean=float(mu_samples.mean()),
        mu_std=float(mu_samples.std(ddof=1)),
        mu_credible_interval=(
            float(np.quantile(mu_samples, 0.025)),
            float(np.quantile(mu_samples, 0.975)),
        ),
        tau_mean=float(tau_samples.mean()),
        tau_std=float(tau_samples.std(ddof=1)),
        prob_positive=float((mu_samples > 0.0).mean()),
        n_cohorts=int(delta_per_cohort.size),
        n_samples_posterior=int(mu_samples.size),
    )
