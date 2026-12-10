"""Taxon hierarchy over the analysis tips, used for clade-level (TreeBH) testing.

Taxon T at rank r (phylum..species) owns the edges whose entire subtree lies
inside T (its stem edge when T is monophyletic, plus all internal edges).  Its
statistic is K_T = sum_{e in T} b_e |f_e| and its null is the intersection
"no flow on any edge inside T".  Polyphyletic GTDB taxa are handled the same
way: only edges fully inside the taxon count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from microflow.engine.space import TransportSpace
from microflow.taxonomy.gtdb import RANK_NAMES


@dataclass
class TaxonHierarchy:
    names: np.ndarray  # taxon names, e.g. 'g__Bacteroides'
    ranks: np.ndarray  # rank names
    parent: np.ndarray  # parent taxon index or -1
    n_tips: np.ndarray
    matrix: sp.csr_matrix  # (E, n_taxa), entries b_e for edges inside the taxon


def build_hierarchy(
    space: TransportSpace, tip_lineage: np.ndarray, *, min_rank: int = 1, max_rank: int = 6
) -> TaxonHierarchy:
    lin = np.asarray(tip_lineage, dtype=object)
    names, ranks, parents, ntips, cols = [], [], [], [], []
    index: dict[tuple[int, str], int] = {}
    rows_all, cols_all, vals_all = [], [], []
    t = space.tree
    for r in range(min_rank, max_rank + 1):
        col = np.array([str(x) for x in lin[:, r]])
        uniq, inv = np.unique(col, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(uniq.size + 1))
        for j, taxon in enumerate(uniq):
            if not taxon:
                continue
            tips = order[bounds[j] : bounds[j + 1]]  # ascending tip indices of the taxon
            # edges entirely inside the taxon lie in the subtree of its MRCA: test only those
            m = int(t.mrca(t.tip_nodes[tips]))
            v = np.arange(max(m, 1), m + int(t.size[m]))
            lo, hi = t.tip_lo[v], t.tip_hi[v]
            cnt = np.searchsorted(tips, hi) - np.searchsorted(tips, lo)
            ok = (hi > lo) & (cnt == hi - lo)
            if not ok.any():
                continue
            e = v[ok] - 1
            mask_n = tips.size
            # parent: nearest named ancestor rank of the first tip in the taxon
            first = int(tips[0])
            par = -1
            for rr in range(r - 1, min_rank - 1, -1):
                pn = str(lin[first, rr])
                if pn and (rr, pn) in index:
                    par = index[(rr, pn)]
                    break
            k = len(names)
            index[(r, taxon)] = k
            names.append(taxon)
            ranks.append(RANK_NAMES[r])
            parents.append(par)
            ntips.append(int(mask_n))
            rows_all.append(e)
            cols_all.append(np.full(e.size, k))
            vals_all.append(space.b[e])
    if names:
        M = sp.csr_matrix(
            (np.concatenate(vals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
            shape=(space.n_edges, len(names)),
        )
    else:
        M = sp.csr_matrix((space.n_edges, 0))
    del cols
    return TaxonHierarchy(
        np.asarray(names, dtype=object),
        np.asarray(ranks, dtype=object),
        np.asarray(parents),
        np.asarray(ntips),
        M,
    )
