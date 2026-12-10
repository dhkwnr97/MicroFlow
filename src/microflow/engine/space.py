r"""Transport space: tip-space <-> edge-space maps on a fixed analysis tree.

Notation (PRD section 4.1)
--------------------------
* tips i = 1..n carry mass; x in the simplex (relative abundance).
* edge e(v) is the edge above non-root node v, with length b_e = tree.length[v].
* A in {0,1}^{E x n}: A[e, i] = 1 iff tip i lies below e.  Subtree mass m = A x.
* KR norm ||v||_KR = sum_e b_e |v_e|.  Tree-Wasserstein W1(x, y) = ||A(x - y)||_KR
  (Evans & Matsen 2012), equal to unnormalised weighted UniFrac.

Edge index convention: edge k <-> node k+1 (all non-root nodes, preorder).
A is never materialised: because tips below any node are contiguous in
preorder, (A d)_e = cumsum(d)[tip_hi] - cumsum(d)[tip_lo].
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from microflow.tree.core import Tree


class TransportSpace:
    def __init__(self, tree: Tree):
        self.tree = tree
        self.n_tips = tree.n_tips
        self.n_edges = tree.n_nodes - 1
        self.b = tree.length[1:].astype(float)
        self.lo = tree.tip_lo[1:]
        self.hi = tree.tip_hi[1:]
        # edge index of each tip's pendant edge
        self.tip_edge = tree.tip_nodes - 1
        self.internal = np.flatnonzero(~tree.is_tip)  # node ids incl. root

    # ---------------------------------------------------------------- maps
    def edge_values(self, d: np.ndarray) -> np.ndarray:
        """A @ d along the last axis: tip-space (..., n) -> edge-space (..., E)."""
        d = np.asarray(d, dtype=float)
        c = np.concatenate([np.zeros(d.shape[:-1] + (1,)), np.cumsum(d, axis=-1)], axis=-1)
        return c[..., self.hi] - c[..., self.lo]

    def tip_values(self, f: np.ndarray) -> np.ndarray:
        """Inverse map on the image of A: tip mass = flow on the tip's pendant edge."""
        return np.asarray(f)[..., self.tip_edge]

    def kr_norm(self, f: np.ndarray) -> np.ndarray:
        return np.abs(np.asarray(f)) @ self.b

    def w1(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(self.kr_norm(self.edge_values(np.asarray(x) - np.asarray(y))))

    def weighted_edge_masses(self, X: np.ndarray) -> np.ndarray:
        """b * (A x) for each sample row: W1 between samples = L1 distance of these rows."""
        return self.edge_values(X) * self.b

    def pairwise_w1(self, X: np.ndarray, block: int = 512) -> np.ndarray:
        """Exact pairwise tree-Wasserstein distances between sample rows of X."""
        from scipy.spatial.distance import cdist

        M = self.weighted_edge_masses(X)
        n = M.shape[0]
        D = np.zeros((n, n))
        for i in range(0, n, block):
            D[i : i + block] = cdist(M[i : i + block], M, metric="cityblock")
        return (D + D.T) / 2.0

    # ------------------------------------------------------- constraints
    def conservation_matrix(self) -> sp.csr_matrix:
        """Rows encode mass conservation for an edge-space vector g (shape (n_internal, E)).

        Internal non-root v:  g[e(v)] - sum_{c in children(v)} g[e(c)] = 0
        Root:                 sum_{c in children(root)} g[e(c)] = 0
        The solution space is exactly image(A restricted to zero-sum tip vectors),
        of dimension n_tips - 1.
        """
        t = self.tree
        rows, cols, vals = [], [], []
        for r, v in enumerate(self.internal):
            if v != 0:
                rows.append(r)
                cols.append(v - 1)
                vals.append(1.0)
            ch = t.children(v)
            rows.extend([r] * ch.size)
            cols.extend((ch - 1).tolist())
            vals.extend([-1.0 if v != 0 else 1.0] * ch.size)
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.internal.size, self.n_edges))

    def conservation_residual(self, f: np.ndarray) -> float:
        return (
            float(np.max(np.abs(self.conservation_matrix() @ np.asarray(f))))
            if self.n_edges
            else 0.0
        )

    # ------------------------------------------------------- clade sums
    def node_content(self, f: np.ndarray) -> np.ndarray:
        """K(v) = sum of b_e |f_e| over all edges in the subtree of v including e(v).

        Uses preorder contiguity of subtrees: O(N).  Returns shape (..., N) with
        K(root) = ||f||_KR.
        """
        w = np.abs(np.asarray(f)) * self.b
        w = np.concatenate([np.zeros(w.shape[:-1] + (1,)), w], axis=-1)  # root has no edge
        S = np.concatenate([np.zeros(w.shape[:-1] + (1,)), np.cumsum(w, axis=-1)], axis=-1)
        idx = np.arange(self.tree.n_nodes)
        return S[..., idx + self.tree.size] - S[..., idx]

    def tips_below(self) -> np.ndarray:
        """Number of tips below each node (N,)."""
        return (self.tree.tip_hi - self.tree.tip_lo).astype(np.int64)

    def indicator_edges(self, tip_mask: np.ndarray) -> np.ndarray:
        """Boolean (E,) - edges whose entire subtree lies within the tip set ``tip_mask``."""
        c = np.concatenate([[0], np.cumsum(np.asarray(tip_mask, dtype=np.int64))])
        inside = c[self.hi] - c[self.lo]
        return inside == (self.hi - self.lo)
