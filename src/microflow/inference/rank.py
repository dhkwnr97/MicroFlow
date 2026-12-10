"""Stratified rank tests: a typical-sample consistency check for the flow (METHODS 4.4a).

The transport flow is a difference of *means* of edge mass, and its branch tests are tests of mean
change.  Microbiome abundances are heavy-tailed: a lineage can be higher in most case samples while
a few control samples carry very large amounts, so that the means barely differ.  The rank test asks
the complementary question, "does a typical case sample carry more of the lineage than a typical
control sample of the same stratum?", and is reported beside the mean test.

Per branch (or module) the estimand is the stratified **relative effect**

.. math::  p = \\sum_k w_k\\,p_k,\\qquad p_k = P(X_{0k} < X_{1k}) + \\tfrac12 P(X_{0k} = X_{1k}),

with van Elteren weights :math:`w_k \\propto n_{1k}n_{0k}/(n_k+1)` (:math:`\\sum_k w_k = 1`);
:math:`p = 1/2` means no tendency in either direction.  Within stratum :math:`k`,
:math:`\\hat p_k = (\\bar R_{1k} - (n_{1k}+1)/2)/n_{0k}` from the within-stratum mid-ranks, and its
variance is estimated from the *placements* (Brunner & Munzel 2000):
:math:`P_{1i}` = number of controls below case :math:`i` (ties count one half), :math:`P_{0j}` likewise,

.. math::  \\widehat{\\operatorname{Var}}\\,\\hat p_k = \\frac{s^2(P_1)}{n_{1k}n_{0k}^2} + \\frac{s^2(P_0)}{n_{0k}n_{1k}^2}.

The studentised statistic :math:`T = (\\hat p - 1/2)/\\sqrt{\\sum_k w_k^2\\widehat{\\operatorname{Var}}\\,\\hat p_k}`
gets a two-sided permutation p-value with labels permuted within strata.  The test is exact under
within-stratum exchangeability and, because the statistic is studentised, asymptotically valid for
:math:`H_0: p = 1/2` when the groups differ in spread (studentised permutation, Neubert & Brunner
2007; Pauly, Asendorf & Konietschke 2016) -- the same logic as the HC3-studentised mean test.
Strata in which either group has fewer than 2 samples carry no variance estimate and are left out.

The **rank omnibus** keeps the van Elteren standardisation (fixed null variance) because its null
hypothesis is exchangeability, for which that statistic is exact: :math:`\\sum_e b_e\\lvert Z^{vE}_e\\rvert`
with :math:`Z^{vE} = T^{vE}/\\sqrt{\\operatorname{Var}_0 T^{vE}}` and
:math:`T^{vE} = \\sum_k \\frac{1}{n_k+1}\\sum_{i\\in k} z_i (R_{ik} - \\bar R_k)`.  It is computed from
the same permutations as the branch statistics.

Cost.  The permutation distribution of :math:`T` needs the within-group ranks for every
permutation (a cumulative sum over the sorted samples of each branch), about
:math:`B\\cdot n\\cdot m` operations for :math:`m` branches.  When that exceeds ``max_work``
(large data sets, e.g. thousands of samples) the branch p-values use the large-sample normal
approximation of :math:`T` instead, which is accurate when every group in every stratum is large;
the rank omnibus always uses permutations.  ``RankResult.method`` records which was used.

Binary contrasts only.  Covariates enter as strata (categorical levels; continuous covariates as
within-stratum quantile groups, see :func:`microflow.analyze.rank_strata`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, rankdata

# Floor of a stratum's variance estimate, relative to the tie-free null variance
# (n+1)/(12 n1 n0) divided by n: binds only under (near-)complete separation, where the
# placement variances are zero.
VAR_FLOOR_FACTOR = 1.0


@dataclass
class RankResult:
    z: np.ndarray  # studentised statistic T per column (positive: higher in cases)
    p: np.ndarray  # two-sided permutation p-value (NaN where the column is constant or untested)
    rel_effect: np.ndarray  # stratified relative effect p-hat (0.5 = no tendency)
    omnibus: float = float("nan")  # sum_j w_j |Z^vE_j| (only with ``weights``)
    p_omnibus: float = float("nan")  # its permutation p-value, same permutations as the columns
    n_used: int = 0  # samples in strata that entered the test
    z_ve: np.ndarray | None = None  # van Elteren standardised statistic per column
    method: str = "permutation"  # branch p-values: "permutation" or "normal" (large data)


@dataclass
class _Stratum:
    n: int
    n1: int
    n0: int
    w: float  # normalised van Elteren weight
    floor: float
    z: np.ndarray  # observed labels (int8)
    Rc: np.ndarray  # centred mid-ranks / (n+1), (n, m)
    order: np.ndarray  # (n, m) sort order per column
    bs: np.ndarray  # (n, m) start position of the tie block of each sorted position
    be1: np.ndarray  # (n, m) end position + 1


def _tie_blocks(sv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end(+1) of the tie block of each position of column-wise sorted values."""
    n = sv.shape[0]
    pos = np.arange(n)[:, None]
    new = np.ones_like(sv, dtype=bool)
    new[1:] = sv[1:] != sv[:-1]
    bs = np.maximum.accumulate(np.where(new, pos, 0), axis=0)
    end = np.ones_like(sv, dtype=bool)
    end[:-1] = sv[1:] != sv[:-1]
    be1 = np.minimum.accumulate(np.where(end, pos + 1, n + 1)[::-1], axis=0)[::-1]
    return bs.astype(np.int32), be1.astype(np.int32)


def _prepare(values: np.ndarray, z: np.ndarray, strata_rows: list[np.ndarray]) -> list[_Stratum]:
    out, raw_w = [], []
    for rows in strata_rows:
        zk = np.asarray(z[rows], dtype=np.int8)
        n = rows.size
        n1 = int(zk.sum())
        n0 = n - n1
        if n1 < 2 or n0 < 2:
            continue
        V = values[rows]
        R = rankdata(V, axis=0)
        Rc = (R - R.mean(axis=0)) / (n + 1.0)
        order = np.argsort(V, axis=0, kind="stable")
        bs, be1 = _tie_blocks(np.take_along_axis(V, order, axis=0))
        floor = VAR_FLOOR_FACTOR * (n + 1.0) / (12.0 * n1 * n0) / n
        out.append(_Stratum(n, n1, n0, 0.0, floor, zk, Rc, order, bs, be1))
        raw_w.append(n1 * n0 / (n + 1.0))
    if out:
        tot = float(np.sum(raw_w))
        for s, a in zip(out, raw_w, strict=True):
            s.w = a / tot
    return out


def _bm_parts(Zs: np.ndarray, st: _Stratum, cols: slice) -> tuple[np.ndarray, np.ndarray]:
    """Relative effect p_k and its variance for label rows ``Zs`` (b, n) and columns ``cols``."""
    order, bs, be1 = st.order[:, cols], st.bs[:, cols], st.be1[:, cols]
    b = Zs.shape[0]
    zs = Zs[:, order]  # (b, n, c): labels in the sorted order of each column
    cs = np.zeros((b, st.n + 1, zs.shape[2]), dtype=np.int32)
    np.cumsum(zs, axis=1, out=cs[:, 1:])
    before = np.take_along_axis(cs, np.broadcast_to(bs[None], (b,) + bs.shape), axis=1)
    upto = np.take_along_axis(cs, np.broadcast_to(be1[None], (b,) + be1.shape), axis=1)
    c1 = (upto - before).astype(np.float32)  # cases in the tie block
    size = (be1 - bs).astype(np.float32)[None]
    before = before.astype(np.float32)
    P1 = (bs[None] - before) + 0.5 * (size - c1)  # controls below a case (ties: one half)
    P0 = before + 0.5 * c1  # cases below a control
    zf = zs.astype(np.float32)
    S1 = np.sum(zf * P1, axis=1, dtype=np.float64)
    S1q = np.sum(zf * P1 * P1, axis=1, dtype=np.float64)
    S0 = st.n1 * st.n0 - S1
    S0q = np.sum((1.0 - zf) * P0 * P0, axis=1, dtype=np.float64)
    n1, n0 = st.n1, st.n0
    v1 = np.maximum(S1q - S1 * S1 / n1, 0.0) / (n1 - 1)
    v0 = np.maximum(S0q - S0 * S0 / n0, 0.0) / (n0 - 1)
    var = v1 / (n1 * n0 * n0) + v0 / (n0 * n1 * n1)
    return S1 / (n1 * n0), np.maximum(var, st.floor)


def _statistics(Zlist: list[np.ndarray], strata: list[_Stratum], cols: slice):
    """Studentised T, relative effect and van Elteren numerator for label rows of every stratum."""
    num = den = te = 0.0
    for Zs, st in zip(Zlist, strata, strict=True):
        pk, vk = _bm_parts(Zs, st, cols)
        num = num + st.w * (pk - 0.5)
        den = den + st.w * st.w * vk
        te = te + Zs.astype(np.float64) @ st.Rc[:, cols]
    return num / np.sqrt(den), num + 0.5, te


def stratified_rank_test(
    values: np.ndarray,
    z: np.ndarray,
    strata_rows: list[np.ndarray],
    *,
    B: int = 9999,
    seed: int = 0,
    weights: np.ndarray | None = None,
    max_cells: int = 4_000_000,
    max_work: float = 3e9,
) -> RankResult:
    """Studentised stratified rank test for every column of ``values`` (samples x columns).

    z: 0/1 labels for all samples; strata_rows: the sample indices of each stratum.
    weights: optional non-negative column weights; then also the van Elteren rank omnibus
    :math:`\\sum_j w_j\\lvert Z^{vE}_j\\rvert` with a permutation p-value from the *same* permutations.
    """
    values = np.asarray(values, dtype=float)
    m = values.shape[1]
    strata = _prepare(values, z, strata_rows)
    nan = np.full(m, np.nan)
    if not strata:
        return RankResult(nan.copy(), nan.copy(), nan.copy())
    var_ve = sum((s.n1 * s.n0 / (s.n * (s.n - 1.0))) * np.sum(s.Rc**2, axis=0) for s in strata)
    ok = var_ve > 0
    sd_ve = np.where(ok, np.sqrt(var_ve), 1.0)
    n_tot = sum(s.n for s in strata)
    rng = np.random.default_rng(seed)
    Zp = [np.vstack([rng.permutation(s.z) for _ in range(B)]) for s in strata]
    w = None
    if weights is not None:
        w = np.where(ok, np.asarray(weights, dtype=float), 0.0) / sd_ve
        omni_perm = np.zeros(B)
    t_obs, eff, te_obs = np.zeros(m), np.zeros(m), np.zeros(m)
    count = np.zeros(m)
    permute = float(B) * n_tot * m <= max_work
    c_step = max(1, min(m, 64))
    for j in range(0, m, c_step):
        cols = slice(j, min(m, j + c_step))
        c = cols.stop - cols.start
        t0, e0, v0 = _statistics([s.z[None] for s in strata], strata, cols)
        t_obs[cols], eff[cols], te_obs[cols] = t0[0], e0[0], v0[0]
        if not permute:
            continue
        a_obs = np.abs(t0[0])
        b_step = max(1, max_cells // max(1, n_tot * c))
        for i in range(0, B, b_step):
            rs = slice(i, min(B, i + b_step))
            tp, _, vp = _statistics([Z[rs] for Z in Zp], strata, cols)
            count[cols] += np.sum(np.abs(tp) >= a_obs - 1e-9 * (1.0 + a_obs), axis=0)
            if w is not None:
                omni_perm[rs] += np.abs(vp) @ w[cols]
    if not permute and w is not None:
        b_step = max(1, max_cells // max(1, n_tot))
        for i in range(0, B, b_step):
            rs = slice(i, min(B, i + b_step))
            vp = sum(Z[rs].astype(np.float64) @ s.Rc for Z, s in zip(Zp, strata, strict=True))
            omni_perm[rs] += np.abs(vp) @ w
    out_t, out_p, out_e = nan.copy(), nan.copy(), nan.copy()
    out_t[ok], out_e[ok] = t_obs[ok], eff[ok]
    if permute:
        out_p[ok] = (count[ok] + 1.0) / (B + 1.0)
    else:
        out_p[ok] = 2.0 * norm.sf(np.abs(t_obs[ok]))
    method = "permutation" if permute else "normal"
    z_ve = np.where(ok, te_obs / sd_ve, np.nan)
    if w is None:
        return RankResult(out_t, out_p, out_e, n_used=n_tot, z_ve=z_ve, method=method)
    omni = float(np.abs(te_obs) @ w)
    p_omni = float((np.sum(omni_perm >= omni - 1e-10 * (1.0 + omni)) + 1.0) / (B + 1.0))
    return RankResult(out_t, out_p, out_e, omni, p_omni, n_tot, z_ve, method)


def van_elteren(values, z, strata_rows, *, B=9999, seed=0, chunk=512, weights=None) -> RankResult:
    """Backward-compatible name for :func:`stratified_rank_test` (v2.0 API)."""
    return stratified_rank_test(values, z, strata_rows, B=B, seed=seed, weights=weights)
