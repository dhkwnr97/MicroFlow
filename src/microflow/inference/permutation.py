r"""Within-stratum permutation inference with studentised statistics (PRD section 5, S2).

Statistic.  For every edge (and every module mass) the pooled within-stratum
coefficient :math:`\hat\beta = \sum_k\tilde z_k^\top e_k/D` is studentised by a
heteroscedasticity-consistent (HC3) sandwich variance

.. math::  \hat V=\frac{1}{D^2}\sum_i \frac{\tilde z_i^2\,r_i^2}{(1-h_i)^2},\qquad
           t=\hat\beta/\sqrt{\hat V},

where :math:`e_k=(I-Q_kQ_k^\top)m_k` are residuals of the reduced model (stratum
intercept + stratum covariates), :math:`r=e-\hat\beta\tilde z` residuals of the full
model, and :math:`h_i=\lVert Q_{k,i}\rVert^2+\tilde z_i^2/D` the leverages of the
full design.

Permutation (Freedman & Lane 1983).  Reduced-model residuals are permuted within
stratum, re-projected onto the residual space and the full model is refitted:
:math:`e^*=(I-QQ^\top)Pe`, :math:`\beta^*=\tilde z^\top e^*/D`, :math:`r^*=e^*-\beta^*\tilde z`,
and :math:`t^*` is computed exactly like :math:`t`.  Without covariates
:math:`(I-QQ^\top)Pe=Pe` and this is permutation of the samples within strata,
which is exact under exchangeability.  Studentising is what makes the test
valid for the *mean* null :math:`\beta_e=0` when groups differ in dispersion or
size (Janssen 1997; Chung & Romano 2013) and what keeps Freedman-Lane accurate
with covariates (Anderson & Legendre 1999): the coefficient alone is not
pivotal (its permutation variance ignores the residual degrees of freedom).

Every statistic is computed for the same permutations, so their dependence is
preserved:
* edges: :math:`|t_e|`, :math:`t_e`, :math:`-t_e` (two-sided and one-sided);
* modules: :math:`|t_M|` for the module's relative mass;
* omnibus (distributional): :math:`\lVert\hat\beta\rVert_{KR}`, exact under exchangeability
  within strata when there are no covariates.  With covariates the unstudentised
  coefficient is not pivotal (section 4.1 of METHODS), so strata with covariates
  use the Huh-Jhun (2001) scheme: residuals are rotated into an orthonormal basis
  U_k of the (n_k - r_k)-dimensional residual space and *those* coordinates are
  permuted (exact for i.i.d. Gaussian errors, approximately exact otherwise).  It detects any difference in the distribution of profiles
  (shifts, and in unbalanced designs also dispersion differences, like PERMANOVA);
  it is *not* a test of the mean null when dispersions differ.
Sums of studentised statistics (sum_e b_e|t_e|, or such sums over a taxon) are
deliberately not used: their permutation distribution depends on the joint
correlation of the edges, which differs between groups when dispersions differ,
and simulations showed strong inflation.  Taxon-level (intersection) and global
mean-shift tests are therefore built from the edge p-values by Simes'
combination (see microflow.inference.multiplicity.simes).

Monte-Carlo p-values are (count + 1)/(B + 1); for edges, a GPD tail replaces the
Monte-Carlo value when fewer than 10 permutation statistics reach the observed
one (see :mod:`microflow.inference.tails`).

The products needed for :math:`t^*` are expanded so that each permutation costs
three matrix products per stratum (plus :math:`2q` for :math:`q` covariate columns):

.. math:: \sum_i w_i r_i^{*2}=\sum_i w_ie_i^{*2}-2\beta^*\sum_i w_i\tilde z_ie^*_i+\beta^{*2}\sum_i w_i\tilde z_i^2 .
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from microflow.engine.contrast import Design, residualise
from microflow.engine.space import TransportSpace
from microflow.inference.tails import gpd_tail_pvalues, mc_pvalue

_TINY = 1e-300


@dataclass
class PermutationResult:
    B: int
    t_edge: np.ndarray  # observed studentised statistics (E,)
    se_edge: np.ndarray  # HC3 standard errors (E,)
    p_edge: np.ndarray  # two-sided, Monte-Carlo (E,)
    p_edge_gpd: np.ndarray  # two-sided with GPD tail where applicable (E,)
    p_edge_pos: np.ndarray  # one-sided, H1: beta_e > 0
    p_edge_neg: np.ndarray  # one-sided, H1: beta_e < 0
    p_module: np.ndarray | None  # (n_modules,) two-sided
    t_module: np.ndarray | None
    p_omnibus: float  # KR norm of beta: distributional test (any difference)
    gpd_used: np.ndarray  # bool (E,)
    se_module: np.ndarray | None = None  # HC3 standard errors of the module masses


@dataclass
class _StratumParts:
    G: np.ndarray  # reduced-model residuals of [edge masses | module masses]  (n_k, F)
    G2: np.ndarray  # G ** 2
    xt: np.ndarray
    w: np.ndarray  # HC3 weights  xt^2 / (1 - h)^2 / D^2
    Q: np.ndarray  # (n_k, q)
    wQ: np.ndarray  # w[:, None] * Q
    a: np.ndarray  # (w * xt)^T Q   (q,)
    GmQ: np.ndarray  # Q^T diag(w) Q  (q, q)
    S0: float  # sum w xt^2
    intercept_only: bool
    Ghat: np.ndarray | None = None  # U^T e (edges only), Huh-Jhun coordinates for the omnibus
    xhat: np.ndarray | None = None  # U^T xt


def _parts(
    space: TransportSpace, X: np.ndarray, design: Design, module_masks: np.ndarray | None
) -> list[_StratumParts]:
    D = design.denom
    out = []
    for st in design.strata:
        Rk = residualise(X, st)  # (n_k, n_tips)
        G = space.edge_values(Rk)
        if module_masks is not None:
            G = np.hstack([G, Rk @ module_masks.T])
        h = np.sum(st.Q**2, axis=1) + st.xt**2 / D
        w = st.xt**2 / np.clip(1.0 - h, 1e-8, None) ** 2 / D**2
        wQ = w[:, None] * st.Q
        part = _StratumParts(
            G,
            G * G,
            st.xt,
            w,
            st.Q,
            wQ,
            (w * st.xt) @ st.Q,
            st.Q.T @ wQ,
            float(np.sum(w * st.xt**2)),
            st.Q.shape[1] == 1,
        )
        if not part.intercept_only:
            from scipy.linalg import qr as _qr

            Qf, _ = _qr(st.Q, mode="full")
            U = Qf[:, st.Q.shape[1] :]
            part.Ghat = U.T @ G[:, : space.n_edges]
            part.xhat = U.T @ st.xt
        out.append(part)
    return out


def studentised(parts: list[_StratumParts], D: float) -> tuple[np.ndarray, np.ndarray]:
    """Observed beta and HC3 variance for every column of G."""
    num = sum(p.xt @ p.G for p in parts)
    beta = num / D
    V = sum(p.w @ p.G2 - 2 * beta * ((p.w * p.xt) @ p.G) + beta**2 * p.S0 for p in parts)
    return beta, np.maximum(V, 0.0)


def _scatter(v: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Rows u_b with u_b[idx[b, i]] = v[i], so that u_b @ G = sum_i v_i G[idx[b, i]]."""
    U = np.empty(idx.shape)
    np.put_along_axis(U, idx, np.broadcast_to(v, idx.shape), axis=1)
    return U


def permuted_stats(
    parts: list[_StratumParts], D: float, idxs: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """beta* and HC3 V* for permutations given per stratum as index arrays (m, n_k).

    Row b of ``idxs[k]`` defines (P e)_i = e[idx[b, i]] in stratum k; the full model
    is refitted on e* = (I - Q Q^T) P e (Freedman-Lane).
    """
    N = SW2 = SW1 = 0.0
    S0 = 0.0
    for p, idx in zip(parts, idxs, strict=True):
        N = N + _scatter(p.xt, idx) @ p.G
        sw2 = _scatter(p.w, idx) @ p.G2
        sw1 = _scatter(p.w * p.xt, idx) @ p.G
        if not p.intercept_only:
            q = p.Q.shape[1]
            c = np.stack([_scatter(p.Q[:, j], idx) @ p.G for j in range(q)])  # c = Q^T P e
            tq = np.stack([_scatter(p.wQ[:, j], idx) @ p.G for j in range(q)])
            sw2 = (
                sw2 - 2 * np.einsum("jmf,jmf->mf", c, tq) + np.einsum("jmf,jl,lmf->mf", c, p.GmQ, c)
            )
            sw1 = sw1 - np.einsum("j,jmf->mf", p.a, c)
        SW2 = SW2 + sw2
        SW1 = SW1 + sw1
        S0 += p.S0
    bstar = N / D
    return bstar, SW2 - 2 * bstar * SW1 + bstar**2 * S0


def run_permutations(
    space: TransportSpace,
    X: np.ndarray,
    design: Design,
    flow_obs: np.ndarray | None = None,
    *,
    B: int = 9999,
    seed: int = 0,
    chunk: int = 100,
    module_masks: np.ndarray | None = None,
    keep_tail: int = 251,
    gpd_below: int = 10,
) -> PermutationResult:
    rng = np.random.default_rng(seed)
    E = space.n_edges
    Mm = None if module_masks is None else np.asarray(module_masks, dtype=float)
    parts = _parts(space, X, design, Mm)
    D = design.denom
    beta, V = studentised(parts, D)
    t_obs = beta / np.sqrt(np.maximum(V, _TINY))
    t_obs[V <= 0] = 0.0
    te = t_obs[:E]
    a_obs = np.abs(te)
    eps = 1e-12 * (1.0 + a_obs)
    b = space.b
    kr_obs = float(np.abs(beta[:E]) @ b)
    cnt_two = np.zeros(E, dtype=np.int64)
    cnt_pos = np.zeros(E, dtype=np.int64)
    cnt_neg = np.zeros(E, dtype=np.int64)
    cnt_kr = 0
    if Mm is not None:
        tm_obs = np.abs(t_obs[E:])
        cnt_mod = np.zeros(tm_obs.size, dtype=np.int64)
    keep = min(keep_tail, B)
    top = np.full((keep, E), -np.inf)
    top_pos = np.full((keep, E), -np.inf)
    top_neg = np.full((keep, E), -np.inf)
    done = 0
    while done < B:
        m = min(chunk, B - done)
        idxs = [
            rng.permuted(np.broadcast_to(np.arange(p.xt.size), (m, p.xt.size)), axis=1)
            for p in parts
        ]
        bstar, Vs = permuted_stats(parts, D, idxs)
        # omnibus: plain permutation in strata without covariates, Huh-Jhun rotation otherwise
        Nom = 0.0
        for p, idx in zip(parts, idxs, strict=True):
            if p.intercept_only:
                Nom = Nom + _scatter(p.xt, idx) @ p.G[:, :E]
            else:
                d = p.xhat.size
                idh = rng.permuted(np.broadcast_to(np.arange(d), (m, d)), axis=1)
                Nom = Nom + _scatter(p.xhat, idh) @ p.Ghat
        bom = Nom / D
        ts = bstar / np.sqrt(np.maximum(Vs, _TINY))
        ts[Vs <= 0] = 0.0
        Te = ts[:, :E]
        aT = np.abs(Te)
        cnt_two += np.sum(aT >= a_obs - eps, axis=0)
        cnt_pos += np.sum(Te >= te - eps, axis=0)
        cnt_neg += np.sum(Te <= te + eps, axis=0)
        cnt_kr += int(np.sum(np.abs(bom) @ b >= kr_obs * (1 - 1e-12)))
        if Mm is not None:
            cnt_mod += np.sum(np.abs(ts[:, E:]) >= tm_obs - 1e-12 * (1 + tm_obs), axis=0)
        if keep:
            top = _merge_top(top, aT, keep)
            top_pos = _merge_top(top_pos, Te, keep)
            top_neg = _merge_top(top_neg, -Te, keep)
        done += m
    p_two = mc_pvalue(cnt_two, B)
    p_gpd, used = _apply_gpd(p_two, cnt_two, top, a_obs, B, keep, gpd_below)
    p_pos, _ = _apply_gpd(mc_pvalue(cnt_pos, B), cnt_pos, top_pos, te, B, keep, gpd_below)
    p_neg, _ = _apply_gpd(mc_pvalue(cnt_neg, B), cnt_neg, top_neg, -te, B, keep, gpd_below)
    return PermutationResult(
        B=B,
        t_edge=te,
        se_edge=np.sqrt(V[:E]),
        p_edge=p_two,
        p_edge_gpd=p_gpd,
        p_edge_pos=p_pos,
        p_edge_neg=p_neg,
        p_module=mc_pvalue(cnt_mod, B) if Mm is not None else None,
        t_module=t_obs[E:] if Mm is not None else None,
        p_omnibus=float((cnt_kr + 1) / (B + 1)),
        gpd_used=used,
        se_module=np.sqrt(V[E:]) if Mm is not None else None,
    )


def _merge_top(top: np.ndarray, new: np.ndarray, keep: int) -> np.ndarray:
    stack = np.vstack([top, new])
    return np.partition(stack, stack.shape[0] - keep, axis=0)[-keep:]


def _apply_gpd(p_mc, count, top, x_obs, B, keep, gpd_below):
    """Replace Monte-Carlo p-values with fewer than ``gpd_below`` exceedances by GPD tails."""
    p = p_mc.copy()
    used = np.zeros(p.size, dtype=bool)
    cand = np.flatnonzero((count < gpd_below) & (x_obs > 0))
    # The GPD models a *tail*: at most the top 10% of the permutation distribution
    # (n_exc <= B/10) and at least 100 exceedances (B >= 1000).  With count < 10 the
    # excess survival at x_obs is then <= 10/100, where the exponential fallback for
    # a fitted xi < 0 lies above the bounded-tail fit (i.e. is conservative).
    n_exc = min(keep - 1, B // 10)
    if n_exc >= 100 and cand.size:
        pg = gpd_tail_pvalues(top[:, cand], x_obs[cand], B, n_exc=n_exc)
        ok = np.isfinite(pg)
        # Knijnenburg et al. (2009): the accepted GPD estimate replaces the MC value.
        p[cand[ok]] = pg[ok]
        used[cand[ok]] = True
    return p, used
