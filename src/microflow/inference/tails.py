r"""Permutation p-values with a generalized Pareto tail (after Knijnenburg et al. 2009).

Monte-Carlo permutation p-values p = (b + 1)/(B + 1) (Phipson & Smyth 2010) are
valid but floored at 1/(B + 1).  When fewer than ``min_exceed`` permutation
statistics reach the observed value, the upper tail of the permutation
distribution is modelled by a generalized Pareto distribution (GPD) fitted to
the N_exc largest permutation statistics:

    p = (N_exc / B) * S_GPD(x_obs - t),

with threshold t midway between the N_exc-th and (N_exc+1)-th largest values.

Estimation and safeguards (vectorised over thousands of edges):
* GPD parameters by probability-weighted moments (Hosking & Wallis 1987), with
  Hosking's shape k = -xi:  k = a0/(a0 - 2 a1) - 2,  sigma = 2 a0 a1/(a0 - 2 a1),
  a0 = mean excess, a1 = mean of x_(j) (n - j)/(n - 1) over ascending excesses.
* The shape is constrained to xi >= 0: a fitted bounded tail (xi < 0) is
  replaced by the exponential tail (xi = 0, sigma = mean excess).  This can only
  increase p-values, i.e. it is conservative.
* Fit check: Kolmogorov-Smirnov distance against the fitted GPD; fits with
  D_n > 1.36 / sqrt(n) (asymptotic 5% critical value) are rejected and the
  Monte-Carlo p-value is kept.
* Where the fit is accepted, the GPD estimate replaces the Monte-Carlo p-value
  (it is not combined with it by a minimum, which would bias p downward).
"""

from __future__ import annotations

import numpy as np


def _gpd_sf(x: np.ndarray, xi: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 0.0)
    small = np.abs(xi) < 1e-9
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gen = np.power(1.0 + xi * x / sigma, -1.0 / np.where(small, 1.0, xi))
    return np.where(small, np.exp(-x / sigma), gen)


def gpd_fit_pwm(exc_sorted_asc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PWM fit of GPD(xi, sigma) to excesses; input (n, m) sorted ascending along axis 0."""
    x = np.asarray(exc_sorted_asc, dtype=float)
    n = x.shape[0]
    j = np.arange(1, n + 1, dtype=float)[:, None]
    a0 = x.mean(axis=0)
    a1 = np.mean(x * (n - j) / (n - 1), axis=0)
    den = a0 - 2.0 * a1
    with np.errstate(divide="ignore", invalid="ignore"):
        k = a0 / den - 2.0
        sigma = 2.0 * a0 * a1 / den
    xi = -k
    bad = ~np.isfinite(xi) | ~np.isfinite(sigma) | (sigma <= 0) | (xi < 0)
    xi = np.where(bad, 0.0, xi)
    sigma = np.where(bad, a0, sigma)
    return xi, sigma


def gpd_tail_pvalues(top: np.ndarray, x_obs: np.ndarray, B: int, n_exc: int = 250) -> np.ndarray:
    """Vectorised GPD tail p-values.

    top:   (K, m) the K >= n_exc + 1 largest permutation statistics per test (any order)
    x_obs: (m,) observed statistics
    Returns (m,) p-values, NaN where the fit is rejected or not applicable.
    """
    top = np.sort(np.asarray(top, dtype=float), axis=0)[::-1]  # descending
    n = min(n_exc, top.shape[0] - 1)
    if n < 30:
        return np.full(top.shape[1], np.nan)
    t = 0.5 * (top[n - 1] + top[n])
    exc = (top[:n] - t)[::-1]  # ascending
    xi, sigma = gpd_fit_pwm(exc)
    F = 1.0 - _gpd_sf(exc, xi[None, :], sigma[None, :])
    i = np.arange(1, n + 1)[:, None]
    D = np.maximum(np.max(i / n - F, axis=0), np.max(F - (i - 1) / n, axis=0))
    ok = (D <= 1.36 / np.sqrt(n)) & (np.asarray(x_obs) > t) & (sigma > 0)
    p = n / B * _gpd_sf(np.asarray(x_obs) - t, xi, sigma)
    return np.where(ok, np.maximum(p, np.finfo(float).tiny), np.nan)


def gpd_tail_pvalue(perm_top: np.ndarray, x_obs: float, B: int, n_exc: int = 250) -> float | None:
    """Scalar convenience wrapper."""
    p = gpd_tail_pvalues(np.asarray(perm_top, dtype=float)[:, None], np.array([x_obs]), B, n_exc)[0]
    return None if not np.isfinite(p) else float(p)


def mc_pvalue(count: np.ndarray, B: int) -> np.ndarray:
    return (np.asarray(count, dtype=float) + 1.0) / (B + 1.0)
