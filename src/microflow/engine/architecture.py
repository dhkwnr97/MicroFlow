r"""Phylogenetic architecture of a flow (PRD section 4.4).

* clade content  K(v) = sum of b_e |f_e| over edges in subtree(v), including e(v).
* phylogenetic Lorenz curve L(t): the largest share of ||f||_KR that can be
  covered by an antichain of clades (no clade contains another) holding at most
  t * n tips.  Solved exactly by a tree knapsack:

      F_tip    = [0, K(tip)]
      F_v[k]   = max( (max-plus convolution of children)[k],  K(v) if k = tips(v) )

  K(v) >= sum of children's contents, so taking the whole clade is optimal once
  the budget allows it.  L(k/n) = F_root[k] / ||f||_KR.
* concentration C_tau = L(tau);  phylogenetic Gini G = 2 * int_0^1 (L(t) - t) dt
  (trapezoid on the grid k/n).
* coherence: share of ||f||_KR on internal edges (phylogenetic coherence).
* depth profile D(r): share of ||f||_KR on edges whose subtree tips all share
  ranks 0..r but not r+1 (r = deepest common rank of the clade).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from microflow.engine.space import TransportSpace

DEPTH_LABELS = ("root", "domain", "phylum", "class", "order", "family", "genus", "species")


def _maxplus(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """h[k] = max_{i+j=k} a[i] + b[j]."""
    if a.size < b.size:
        a, b = b, a
    h = np.full(a.size + b.size - 1, -np.inf)
    for j in range(b.size):
        seg = h[j : j + a.size]
        np.maximum(seg, a + b[j], out=seg)
    return h


def lorenz(space: TransportSpace, f: np.ndarray) -> np.ndarray:
    """Phylogenetic Lorenz curve on the grid t = k/n, k = 0..n (length n+1)."""
    t = space.tree
    K = space.node_content(f)
    total = K[0]
    if total <= 0:
        return np.zeros(space.n_tips + 1)
    tips_below = space.tips_below()
    F: dict[int, np.ndarray] = {}
    for v in range(t.n_nodes - 1, -1, -1):
        ch = t.children(v)
        if ch.size == 0:
            F[v] = np.array([0.0, K[v]])
            continue
        acc = F.pop(int(ch[0]))
        for c in ch[1:]:
            acc = _maxplus(acc, F.pop(int(c)))
        acc[tips_below[v]] = max(acc[tips_below[v]], K[v])
        np.maximum.accumulate(acc, out=acc)
        F[v] = acc
    return F[0] / total


def coherence(space: TransportSpace, f: np.ndarray) -> float:
    """Share of ||f||_KR carried by internal (non-pendant) edges.

    Internal edges carry the *net* change of whole clades, so this share is large
    when related tips change in the same direction (phylogenetic coherence) and
    small when effects are scattered across the tree, where clade sums cancel.
    Note the contrast with C_tau: deep coherent shifts put mass on edges that
    span many tips, which *lowers* the tip-budget concentration C_tau.
    """
    w = np.abs(np.asarray(f)) * space.b
    tot = w.sum()
    internal = ~space.tree.is_tip[1:]
    return float(w[internal].sum() / tot) if tot > 0 else 0.0


def concentration(L: np.ndarray, tau: float = 0.1) -> float:
    n = L.size - 1
    x = tau * n
    k = int(np.floor(x))
    if k >= n:
        return float(L[-1])
    return float(L[k] + (x - k) * (L[k + 1] - L[k]))


def gini(L: np.ndarray) -> float:
    n = L.size - 1
    tgrid = np.linspace(0.0, 1.0, n + 1)
    trap = getattr(np, "trapezoid", None) or np.trapz  # noqa: NPY201 (fallback for NumPy < 2)
    return float(2.0 * trap(L - tgrid, tgrid))


def node_shared_rank(space: TransportSpace, tip_lineage: np.ndarray) -> np.ndarray:
    """For each node, number of leading ranks (0..7) shared by all tips below it."""
    t = space.tree
    lin = np.asarray(tip_lineage, dtype=object)
    codes = np.full(lin.shape, -1, dtype=np.int64)
    for r in range(lin.shape[1]):
        col = lin[:, r]
        valid = np.array([bool(x) for x in col])
        _, inv = np.unique(np.where(valid, col, ""), return_inverse=True)
        codes[:, r] = np.where(valid, inv, -1)

    def lcp(a: np.ndarray, b: np.ndarray) -> int:
        k = 0
        while k < a.size and a[k] >= 0 and a[k] == b[k]:
            k += 1
        return k

    shared = np.zeros(t.n_nodes, dtype=np.int64)
    rep = t.tip_lo  # first tip index below each node
    for v in range(t.n_nodes - 1, -1, -1):
        ch = t.children(v)
        if ch.size == 0:
            c = codes[t.tip_lo[v]]
            k = 0
            while k < c.size and c[k] >= 0:
                k += 1
            shared[v] = k
        else:
            s = 7
            rv = codes[rep[v]]
            for c in ch:
                s = min(s, int(shared[c]), lcp(rv, codes[rep[c]]))
            shared[v] = s
    return shared


def depth_profile(
    space: TransportSpace, f: np.ndarray, shared_rank: np.ndarray
) -> dict[str, float]:
    w = np.abs(np.asarray(f)) * space.b
    tot = w.sum()
    ranks = shared_rank[1:]  # edge k <-> node k+1
    out = {}
    for r, lab in enumerate(DEPTH_LABELS):
        out[lab] = float(w[ranks == r].sum() / tot) if tot > 0 else 0.0
    return out


@dataclass
class ModuleSet:
    """Named sets of analysis tips (e.g. oral modules defined by genus lists)."""

    names: list[str]
    masks: np.ndarray  # (n_modules, n_tips) bool

    @classmethod
    def from_genera(cls, modules: dict[str, list[str]], tip_lineage: np.ndarray) -> ModuleSet:
        genus = np.array([str(x) for x in np.asarray(tip_lineage, dtype=object)[:, 5]])
        names, masks = [], []
        for name, genera in modules.items():
            gl = {g if g.startswith("g__") else "g__" + g for g in genera}
            names.append(name)
            masks.append(np.isin(genus, list(gl)))
        return cls(names, np.asarray(masks, dtype=bool))


def module_influx(tip_flow: np.ndarray, modules: ModuleSet) -> np.ndarray:
    """Net mass change of each module's tips (= sum of flows on its root edges)."""
    return modules.masks.astype(float) @ np.asarray(tip_flow, dtype=float)


def module_internal_kr(space: TransportSpace, f: np.ndarray, modules: ModuleSet) -> np.ndarray:
    out = []
    for m in modules.masks:
        inside = space.indicator_edges(m)
        out.append(float(np.sum(np.abs(f[inside]) * space.b[inside])))
    return np.asarray(out)
