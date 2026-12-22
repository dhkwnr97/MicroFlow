"""Optional sensitivity and prediction tools. No changes to inferential decisions."""

import numpy as np
from scipy.special import ndtr, softmax


def bounds(x, weights, low, high, rho=1.0):
    """Sharp interval for a linear contrast under fractional assignment.

    low/high give per-feature extremes of the target score. rho limits
    between-sample diameter on the normalized [0, 1] score scale.
    """
    x, w, lower, h = map(lambda a: np.asarray(a, float), (x, weights, low, high))
    if (
        x.ndim != 2
        or w.shape != (len(x),)
        or lower.shape != h.shape
        or lower.shape != (x.shape[1],)
        or not all(np.isfinite(a).all() for a in (x, w, lower, h))
        or np.any(x < 0)
        or np.any(lower > h)
        or not 0 <= rho <= 1
    ):
        raise ValueError("invalid assignment problem")
    b = w @ x
    center = b @ ((h + lower) / 2)
    radius = ((1 - rho) * abs(b) + rho * (abs(w) @ x)) @ ((h - lower) / 2)
    return center - radius, center + radius


def oral_effects(periodontal, upper, case):
    """Unadjusted single-study [P,U,P-U,P+U] differences and HC3 SEs."""
    p, u, c = map(lambda v: np.asarray(v, float), (periodontal, upper, case))
    if (
        p.ndim != 1
        or p.shape != u.shape
        or c.shape != p.shape
        or not np.isin(c, [0, 1]).all()
        or not np.isfinite([p, u]).all()
        or (p < 0).any()
        or (u < 0).any()
        or (p + u > 1 + 1e-10).any()
    ):
        raise ValueError("expected disjoint relative masses and binary labels")
    a = np.column_stack([p, u, p - u, p + u])
    groups = [a[c == i] for i in (0, 1)]
    if min(map(len, groups)) < 2:
        raise ValueError("insufficient observations")
    return groups[1].mean(0) - groups[0].mean(0), np.sqrt(
        sum(g.var(0, ddof=1) / (len(g) - 1) for g in groups)
    )


def predict_study(y, se, new_se, scale=0.01, prior_sd=0.05, nodes=2048):
    """Normal-normal random effects with half-normal heterogeneity prior.

    Return mixture weights, means, predictive SDs and P(new estimate > 0).
    new_se=0 targets latent effects. Inputs are proportions.
    """
    y, s = np.asarray(y, float), np.asarray(se, float)
    if (
        y.ndim != 1
        or y.shape != s.shape
        or len(y) < 2
        or not np.isfinite([y, s]).all()
        or (s <= 0).any()
        or not np.isfinite([scale, prior_sd, new_se]).all()
        or min(scale, prior_sd) <= 0
        or new_se < 0
        or nodes < 64
    ):
        raise ValueError("invalid study estimates or prior")
    # Midpoint integration on a quadratic grid, including its Jacobian.
    t = (np.arange(nodes) + 0.5) / nodes
    tau = 8 * scale * t * t
    v = s**2 + tau[:, None] ** 2
    var = 1 / (prior_sd**-2 + (1 / v).sum(1))
    m = var * ((1 / v) @ y)
    residual = ((y - m[:, None]) ** 2 / v).sum(1) + (m / prior_sd) ** 2
    prob = softmax(
        np.log(t) + 0.5 * (np.log(var) - np.log(v).sum(1) - residual - (tau / scale) ** 2)
    )
    sd = np.sqrt(var + tau**2 + new_se**2)
    return prob, m, sd, float(prob @ ndtr(m / sd))
