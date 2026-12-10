"""Stratified rank-sum (van Elteren) tests: a typical-sample consistency check for the flow.

The transport flow is a difference of *means* of edge mass, and its branch tests are tests of mean
change. Microbiome abundances are heavy-tailed: a lineage can be higher in most case samples while a
few control samples carry very large amounts, so that the means barely differ. The van Elteren
(1960) test asks the complementary question, "is the edge mass of a typical case sample larger than
that of a typical control sample from the same stratum?", and is reported beside the mean test.

Statistic per edge (or module): with within-stratum mid-ranks :math:`R_{ik}` and weights
:math:`w_k = 1/(n_k+1)`, :math:`T=\\sum_k w_k\\sum_{i\\in k} z_i R_{ik}`. Under within-stratum
exchangeability its mean and variance are

.. math::  E T = \\sum_k w_k n_{1k}\\,\\bar R_k,\\qquad
           \\operatorname{Var} T = \\sum_k w_k^2 \\frac{n_{1k}n_{0k}}{n_k(n_k-1)}\\sum_{i\\in k}(R_{ik}-\\bar R_k)^2 .

The standardised :math:`Z=(T-ET)/\\sqrt{\\operatorname{Var}T}` gives the direction; its p-value is a
two-sided permutation p-value with labels permuted within strata (exact; ties handled by mid-ranks).
Binary contrasts without covariates only: a rank test cannot adjust for covariates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata


@dataclass
class RankResult:
    z: np.ndarray  # standardised van Elteren statistic per column (positive: higher in cases)
    p: np.ndarray  # two-sided permutation p-value (NaN where the column is constant or untested)
    omnibus: float = float("nan")  # sum_j w_j |Z_j| (only with ``weights``)
    p_omnibus: float = float("nan")  # its permutation p-value, same permutations as the columns


def _prepare(values: np.ndarray, z: np.ndarray, strata_rows: list[np.ndarray]):
    """Weighted, centred mid-ranks per stratum, the observed statistic and its null SD."""
    m = values.shape[1]
    blocks, zs = [], []
    t_obs = np.zeros(m)
    var_t = np.zeros(m)
    for rows in strata_rows:
        zk = z[rows].astype(float)
        n = rows.size
        n1 = zk.sum()
        if n < 2 or n1 == 0 or n1 == n:
            continue
        R = rankdata(values[rows], axis=0)  # mid-ranks within the stratum
        Rc = (R - R.mean(axis=0)) / (n + 1.0)  # weight 1/(n+1); centred, so E T = 0
        t_obs += zk @ Rc
        var_t += (n1 * (n - n1) / (n * (n - 1.0))) * np.sum(Rc**2, axis=0)
        blocks.append(Rc)
        zs.append(zk)
    return blocks, zs, t_obs, np.sqrt(var_t)


def van_elteren(
    values: np.ndarray,
    z: np.ndarray,
    strata_rows: list[np.ndarray],
    *,
    B: int = 9999,
    seed: int = 0,
    chunk: int = 512,
    weights: np.ndarray | None = None,
) -> RankResult:
    """Van Elteren test for every column of ``values`` (samples x columns).

    z: 0/1 labels for all samples; strata_rows: the sample indices of each stratum.
    weights: optional non-negative column weights; then also the omnibus statistic
    :math:`\\sum_j w_j\\lvert Z_j\\rvert` with a permutation p-value from the *same* permutations
    (exact under within-stratum exchangeability, like the KR omnibus of the mean flow).
    """
    values = np.asarray(values, dtype=float)
    m = values.shape[1]
    blocks, zs, t_obs, sd = _prepare(values, z, strata_rows)
    out_z = np.full(m, np.nan)
    out_p = np.full(m, np.nan)
    if not blocks:
        return RankResult(out_z, out_p)
    ok = sd > 0
    out_z[ok] = t_obs[ok] / sd[ok]
    rng = np.random.default_rng(seed)
    # permuted labels: one row per permutation, stratum blocks concatenated (B x n)
    Zp = np.hstack([np.vstack([rng.permutation(zk) for _ in range(B)]) for zk in zs])
    Rall = np.vstack(blocks)
    a_obs = np.abs(t_obs)
    count = np.zeros(m)
    w = None
    if weights is not None:
        w = np.where(ok, np.asarray(weights, dtype=float), 0.0) / np.where(ok, sd, 1.0)
        omni_perm = np.zeros(B)
    for j in range(0, m, chunk):
        sl = slice(j, j + chunk)
        tp = Zp @ Rall[:, sl]  # B x chunk permuted statistics (E T = 0)
        count[sl] = np.sum(np.abs(tp) >= a_obs[sl] - 1e-10 * (1.0 + a_obs[sl]), axis=0)
        if w is not None:
            omni_perm += np.abs(tp) @ w[sl]
    out_p[ok] = (count[ok] + 1.0) / (B + 1.0)
    if w is None:
        return RankResult(out_z, out_p)
    omni = float(a_obs @ w)
    p_omni = float((np.sum(omni_perm >= omni - 1e-10 * (1.0 + omni)) + 1.0) / (B + 1.0))
    return RankResult(out_z, out_p, omni, p_omni)
