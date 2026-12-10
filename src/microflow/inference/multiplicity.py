r"""Multiple-testing procedures (PRD section 5, S3-S4).

* Benjamini-Hochberg (BH; FDR under independence/PRDS) and Benjamini-Yekutieli
  (BY; FDR under arbitrary dependence) adjusted p-values.
* Partial conjunction (Benjamini & Heller 2008): H^{u/D}: fewer than u of the D
  contrasts are non-null.  Bonferroni combination p^{u/D} = min(1, (D-u+1) p_(u)),
  valid under arbitrary dependence among the D p-values.  The *directional*
  version asks for u contrasts with the same sign: it combines one-sided
  p-values separately for each direction and doubles the smaller (Bonferroni over
  the two directions).
* TreeBH (Bogomolov, Peterson, Benjamini & Sabatti 2021) over the GTDB rank
  hierarchy.  Each taxon hypothesis is the intersection null "no flow on any
  edge inside the taxon" tested with its own permutation p-value.  Families are
  the children of a selected parent; a family at depth l is tested by BH at
  level q * prod_{ancestor families j} R_j / |F_j|.
  Selective-FDR control is proven for independent p-values and for Simes-type
  combinations under PRDS; with permutation p-values of nested clades the
  guarantee is approximate, so flat BY over all taxa is reported alongside.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    o = np.argsort(pv)
    q = pv[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    res = np.empty(m)
    res[o] = np.minimum(q, 1.0)
    out[ok] = res
    return out


def by(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = int(np.isfinite(p).sum())
    c = np.sum(1.0 / np.arange(1, m + 1)) if m else 1.0
    return np.minimum(bh(p) * c, 1.0)


def partial_conjunction(P: np.ndarray, u: int) -> np.ndarray:
    """Bonferroni partial-conjunction p-values; P is (D, m)."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    D = P.shape[0]
    if not 1 <= u <= D:
        raise ValueError("u must be between 1 and D")
    Ps = np.sort(P, axis=0)
    return np.minimum(1.0, (D - u + 1) * Ps[u - 1])


def partial_conjunction_directional(
    P_pos: np.ndarray, P_neg: np.ndarray, u: int
) -> tuple[np.ndarray, np.ndarray]:
    """Directional PC p-values and the direction (+1/-1) of the smaller one."""
    pp = partial_conjunction(P_pos, u)
    pn = partial_conjunction(P_neg, u)
    p = np.minimum(1.0, 2.0 * np.minimum(pp, pn))
    return p, np.where(pp <= pn, 1, -1)


@dataclass
class TreeBHResult:
    selected: np.ndarray  # bool per hypothesis
    level_q: np.ndarray  # BH level used for the family of each tested hypothesis (nan if untested)


def tree_bh(parent: np.ndarray, p: np.ndarray, q: float = 0.05) -> TreeBHResult:
    """TreeBH on a forest of hypotheses.

    parent[i] = index of the parent hypothesis, or -1 for top-level hypotheses
    (which together form the first family).  Parents must precede children in
    the arrays.  Hypotheses with a NaN p-value were removed by a label-blind filter and are
    left out of their family (neither counted in its BH step nor in the size ratio that sets
    the level of the next family).
    """
    parent = np.asarray(parent)
    p = np.asarray(p, dtype=float)
    n = p.size
    selected = np.zeros(n, dtype=bool)
    level = np.full(n, np.nan)
    children: dict[int, list[int]] = {}
    for i in range(n):
        children.setdefault(int(parent[i]), []).append(i)
    # queue of (parent id, q for its children family)
    queue = [(-1, q)]
    while queue:
        par, qf = queue.pop(0)
        fam = np.asarray(children.get(par, []), dtype=np.int64)
        fam = fam[np.isfinite(p[fam])]  # untested hypotheses (NaN) are not in the family
        if fam.size == 0:
            continue
        adj = bh(p[fam])
        sel = fam[adj <= qf]
        level[fam] = qf
        selected[sel] = True
        if sel.size:
            ratio = sel.size / fam.size
            for s in sel:
                queue.append((int(s), qf * ratio))
    return TreeBHResult(selected, level)


def simes(p: np.ndarray) -> float:
    """Simes (1986) combination p = min_j m p_(j) / j for the intersection of m nulls.

    Valid under independence and positive regression dependence (PRDS; Sarkar 1998);
    the basis of the node p-values in TreeBH (Bogomolov et al. 2021).
    """
    p = np.sort(np.asarray(p, dtype=float)[np.isfinite(p)])
    if p.size == 0:
        return 1.0
    return float(min(1.0, np.min(p.size * p / np.arange(1, p.size + 1))))


def simes_sets(p: np.ndarray, membership) -> np.ndarray:
    """Simes p-value for each column of a sparse 0/nonzero membership matrix (rows = items).

    A set with no finite item p-value (all items untested) gets NaN: it is not tested either.
    """
    import scipy.sparse as sps

    M = sps.csc_matrix(membership)
    out = np.full(M.shape[1], np.nan)
    for j in range(M.shape[1]):
        rows = M.indices[M.indptr[j] : M.indptr[j + 1]]
        if rows.size and np.isfinite(p[rows]).any():
            out[j] = simes(p[rows])
    return out
