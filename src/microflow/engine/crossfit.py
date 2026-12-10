r"""Cross-fitted (sample-split) estimators of norm-type quantities (PRD section 4.5).

||f_hat||_KR is biased upward: if f_hat_e ~ N(f_e, s_e^2) then under f = 0,
E||f_hat||_KR = sqrt(2/pi) * sum_e b_e s_e > 0.  Splitting every stratum into
halves A and B (balanced within label for binary predictors) gives independent
estimates and the cross-fitted statistic

    T = 1/2 sum_e b_e [ sgn(f^A_e) f^B_e + sgn(f^B_e) f^A_e ],

with E[T] = 1/2 sum_e b_e |f_e| [(1 - 2 Phi(-|f_e|/s^A_e)) + (1 - 2 Phi(-|f_e|/s^B_e))]
under the Gaussian approximation.  Without that approximation, when the half
estimates are independent and unbiased, E[T] = 0 under f = 0 and E[T] <= ||f||_KR.  The same
construction debiases flow distances (apply it to f^(d) - f^(d')).
Repeating over several random splits and averaging keeps the expectation and
reduces variance.
"""

from __future__ import annotations

import numpy as np

from microflow.engine.contrast import build_design, estimate
from microflow.engine.space import TransportSpace


def split_halves(
    z: np.ndarray, strata: np.ndarray, rng: np.random.Generator, *, paired: bool | None = None
) -> np.ndarray:
    """0/1 half assignment.

    * Paired designs (every stratum = one subject with <= 2 samples): whole
      subjects are split between halves, so each half keeps complete pairs.
    * Otherwise: within each stratum x (binary) label cell the samples are shuffled
      and dealt alternately, starting with a random half, so an odd sample (e.g. a
      study's single case) is not always sent to the same half.
    """
    z = np.asarray(z, dtype=float)
    strata = np.asarray(strata).astype(str)
    ok = np.isfinite(z)
    half = np.full(z.shape, -1)
    if paired is None:
        _, counts = np.unique(strata[ok], return_counts=True)
        paired = counts.size > 0 and counts.max() <= 2 and np.mean(counts == 2) > 0.5
    if paired:
        subj = rng.permutation(np.unique(strata[ok]))
        for j, s in enumerate(subj):
            half[ok & (strata == s)] = j % 2
        return half
    binary = np.unique(z[ok]).size <= 2
    keys = np.char.add(strata, np.where(ok, z.astype(str), "c")) if binary else strata
    for k in np.unique(keys[ok]):
        idx = rng.permutation(np.flatnonzero((keys == k) & ok))
        start = int(rng.integers(2))
        half[idx[0::2]] = start
        half[idx[1::2]] = 1 - start
    return half


def half_flows(
    space: TransportSpace, X, z, strata, covariates=None, rng=None, paired: bool | None = None
):
    rng = np.random.default_rng(rng)
    h = split_halves(z, strata, rng, paired=paired)
    out = []
    for part in (0, 1):
        zz = np.where(h == part, z, np.nan)
        des = build_design(zz, strata, covariates)
        out.append(estimate(space, X, des, with_se=False).flow)
    return out[0], out[1]


def crossfit_norm(space: TransportSpace, fA: np.ndarray, fB: np.ndarray) -> float:
    return float(0.5 * np.sum(space.b * (np.sign(fA) * fB + np.sign(fB) * fA)))


def crossfit_kr(
    space: TransportSpace,
    X,
    z,
    strata,
    covariates=None,
    *,
    n_splits: int = 10,
    seed: int = 0,
    paired: bool | None = None,
):
    """Mean and per-split values of the cross-fitted KR norm of the contrast flow."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_splits):
        fA, fB = half_flows(space, X, z, strata, covariates, rng, paired=paired)
        vals.append(crossfit_norm(space, fA, fB))
    vals = np.asarray(vals)
    return float(vals.mean()), vals
