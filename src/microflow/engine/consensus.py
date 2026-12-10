r"""Consensus decomposition of several flows (PRD section 4.3).

Given flows f^(1..D) on one tree and weights w_d > 0 (sum 1):

* **KR median** (primary).  g_LP = argmin_{g in F} V(g),
  V(g) = sum_d w_d ||f^(d) - g||_KR, F = conservation-satisfying flows.
  V's minimiser is the Fermat-Weber median of the signed measures under the
  Kantorovich-Rubinstein norm (breakdown point about 1/2).  The minimiser need
  not be unique, so we select **lexicographically**: among all minimisers, the
  one with smallest ||g||_KR (the most conservative shared flow).  Both stages
  are linear programs (HiGHS).  The optimal value V* is always unique.

* **Sign-concordant core** (secondary).  Per edge, if every f^(d)_e > 0 the
  feasible interval is [0, min_d f^(d)_e]; if every f^(d)_e < 0 it is
  [max_d f^(d)_e, 0]; otherwise {0}.  g_core maximises sum_e b_e s_e g_e within
  those bounds and F.  Because 0 <= s_e g_e <= |f^(d)_e| edgewise,
  ||f^(d)||_KR = ||g_core||_KR + ||f^(d) - g_core||_KR exactly (additivity).

* Shared fractions: S_LP = 1 - V(g_LP)/V(0), S_core = ||g_core|| / sum_d w_d ||f^(d)||,
  with 0 <= S_core <= S_LP <= 1 (g_core is feasible for the LP and by
  additivity V(g_core) = V(0)(1 - S_core)).

The edgewise median is deliberately *not* offered: it violates conservation
(see tests/unit/test_consensus.py::test_edgewise_median_breaks_conservation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from microflow.engine.space import TransportSpace


@dataclass
class ConsensusResult:
    g: np.ndarray  # shared flow (E,)
    residuals: np.ndarray  # (D, E) f^(d) - g
    objective: float  # V(g)
    v0: float  # V(0)
    shared_fraction: float  # 1 - V(g)/V(0)
    method: str
    weights: np.ndarray
    conservation_residual: float


def _weights(D: int, weights) -> np.ndarray:
    w = np.full(D, 1.0 / D) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (D,) or np.any(w <= 0):
        raise ValueError("weights must be positive, one per flow")
    return w / w.sum()


def objective(space: TransportSpace, F: np.ndarray, g: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * space.kr_norm(F - g[None, :])))


def kr_median(
    space: TransportSpace, F: np.ndarray, weights=None, *, rel_tol: float = 1e-7
) -> ConsensusResult:
    """Lexicographic KR median of flows F (D x E) subject to mass conservation.

    The LPs are solved on flows rescaled to max |F| = 1 (better conditioning for
    HiGHS); results are mapped back.  Stage 2 allows the objective to exceed the
    stage-1 optimum by a relative ``rel_tol`` to absorb solver tolerances.
    """
    F_in = np.atleast_2d(np.asarray(F, dtype=float))
    scale = float(np.max(np.abs(F_in))) or 1.0
    F = F_in / scale
    D, E = F.shape
    w = _weights(D, weights)
    b = space.b
    Aeq_g = space.conservation_matrix()
    n_int = Aeq_g.shape[0]
    # variables: [g (E), t (D*E)]
    I_E = sp.identity(E, format="csr")
    blocks_pos, blocks_neg = [], []
    for d in range(D):
        sel = sp.csr_matrix(
            (np.full(E, -1.0), (np.arange(E), d * E + np.arange(E))), shape=(E, D * E)
        )
        blocks_pos.append(sp.hstack([I_E, sel]))  #  g - t <= f
        blocks_neg.append(sp.hstack([-I_E, sel]))  # -g - t <= -f
    A_ub = sp.vstack(blocks_pos + blocks_neg, format="csr")
    b_ub = np.concatenate([F.reshape(-1), -F.reshape(-1)])
    A_eq = sp.hstack([Aeq_g, sp.csr_matrix((n_int, D * E))], format="csr")
    b_eq = np.zeros(n_int)
    c = np.concatenate([np.zeros(E), (w[:, None] * b[None, :]).reshape(-1)])
    bounds = [(None, None)] * E + [(0, None)] * (D * E)
    r1 = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r1.status != 0:
        raise RuntimeError(f"KR-median stage 1 failed: {r1.message}")
    vstar = float(r1.fun)
    # stage 2: minimise ||g||_KR subject to V(g) <= V* (1 + tol); add u >= |g|
    n_var = E + D * E
    cap = vstar * (1 + rel_tol) + 1e-9
    A_ub2 = sp.vstack(
        [
            sp.hstack([A_ub, sp.csr_matrix((A_ub.shape[0], E))]),
            sp.hstack([sp.csr_matrix(c[None, :]), sp.csr_matrix((1, E))]),
            sp.hstack([I_E, sp.csr_matrix((E, D * E)), -I_E]),  #  g - u <= 0
            sp.hstack([-I_E, sp.csr_matrix((E, D * E)), -I_E]),  # -g - u <= 0
        ],
        format="csr",
    )
    b_ub2 = np.concatenate([b_ub, [cap], np.zeros(2 * E)])
    A_eq2 = sp.hstack([A_eq, sp.csr_matrix((n_int, E))], format="csr")
    c2 = np.concatenate([np.zeros(n_var), b])
    bounds2 = bounds + [(0, None)] * E
    r2 = linprog(c2, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq2, b_eq=b_eq, bounds=bounds2, method="highs")
    if r2.status != 0:
        raise RuntimeError(f"KR-median stage 2 failed: {r2.message}")
    g = r2.x[:E] * scale
    F = F_in
    v = objective(space, F, g, w)
    v0 = float(np.sum(w * space.kr_norm(F)))
    return ConsensusResult(
        g=g,
        residuals=F - g[None, :],
        objective=v,
        v0=v0,
        shared_fraction=(1.0 - v / v0) if v0 > 0 else 0.0,
        method="kr_median_lexicographic",
        weights=w,
        conservation_residual=space.conservation_residual(g),
    )


def shared_core(space: TransportSpace, F: np.ndarray, weights=None) -> ConsensusResult:
    """Sign-concordant shared core with exact KR additivity."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    D, E = F.shape
    w = _weights(D, weights)
    pos = np.all(F > 0, axis=0)
    neg = np.all(F < 0, axis=0)
    lo = np.zeros(E)
    hi = np.zeros(E)
    hi[pos] = F[:, pos].min(axis=0)
    lo[neg] = F[:, neg].max(axis=0)
    s = np.where(pos, 1.0, np.where(neg, -1.0, 0.0))
    Aeq = space.conservation_matrix()
    res = linprog(
        -space.b * s,
        A_eq=Aeq,
        b_eq=np.zeros(Aeq.shape[0]),
        bounds=list(zip(lo, hi, strict=True)),
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(f"shared core LP failed: {res.message}")
    g = np.clip(res.x, lo, hi)  # remove solver round-off outside bounds
    v = objective(space, F, g, w)
    tot = float(np.sum(w * space.kr_norm(F)))
    return ConsensusResult(
        g=g,
        residuals=F - g[None, :],
        objective=v,
        v0=tot,
        shared_fraction=(float(space.kr_norm(g)) / tot) if tot > 0 else 0.0,
        method="sign_concordant_core",
        weights=w,
        conservation_residual=space.conservation_residual(g),
    )


def projection(
    space: TransportSpace, f_user: np.ndarray, g: np.ndarray, *, nonnegative: bool = False
) -> tuple[float, float]:
    """lambda* = argmin_l ||f - l g||_KR (a weighted median) and S_u = 1 - ||f - l* g|| / ||f||.

    ||f - l g||_KR = sum_{g_e != 0} b_e |g_e| |f_e/g_e - l| + const, so l* is the
    weighted median of the ratios f_e/g_e with weights b_e |g_e|.  S_u is in [0, 1]
    because l = 0 is admissible.  With ``nonnegative`` the minimum is over l >= 0
    (projection on the ray of g): the objective is convex in l, so the constrained
    minimiser is max(0, l*).  Use it when "explained by g" must mean "in the
    direction of g" (a flow opposite to g then has S = 0, not 1).
    """
    f_user = np.asarray(f_user, dtype=float)
    nz = (g != 0) & (space.b > 0)
    if not np.any(nz):
        return 0.0, 0.0
    r = f_user[nz] / g[nz]
    wts = space.b[nz] * np.abs(g[nz])
    o = np.argsort(r)
    cw = np.cumsum(wts[o])
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    lam = float(r[o][k])
    if nonnegative:
        lam = max(0.0, lam)
    nf = float(space.kr_norm(f_user))
    s_u = 1.0 - float(space.kr_norm(f_user - lam * g)) / nf if nf > 0 else 0.0
    return lam, s_u
