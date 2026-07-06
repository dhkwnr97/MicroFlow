r"""Phylogenetic-tree representation for the closed-form transport engine.

The engine needs exactly one primitive from the tree: the cumulative mass below
each edge, :math:`p_e = \sum_{j \in \Gamma(e)} p_j`, where :math:`\Gamma(e)` is
the set of leaves descending below edge ``e``. A single postorder traversal
computes it in :math:`O(|E|)` per sample (children are visited before parents):
leaves seed from the abundance vector; internal nodes sum their children.

Edges are the non-root nodes (each node's edge connects it to its parent), with
branch length ``b_e`` = the node's branch length. The root has no incoming edge.
The edges descending *directly* from the root partition all leaves, so for any
distribution summing to 1 their cumulative masses sum to 1 — the basis of the
mass-conservation invariant ``sum_{root-children} f_e = 0``.

This module is **pure numpy + scikit-bio newick parsing**; no torch, no GPU
(``.claude/rules/transport-engine.md``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skbio import TreeNode


@dataclass(frozen=True)
class PhyloTree:
    r"""A rooted phylogenetic tree whose leaves are the abundance-table features.

    Construct via :meth:`from_newick`. Abundance vectors passed to
    :meth:`edge_masses` must be aligned to :attr:`leaf_ids` order (the
    ingest/align step guarantees this).

    Attributes:
        tree_identity: Tree version/release tag (e.g. 'GTDB r220').
        leaf_ids: Leaf (feature) identifiers, in the column order expected by
            :meth:`edge_masses`.
        edge_ids: Per-edge identifier (internal-node / clade name where the
            newick provides one, else a synthetic ``edge<k>``), aligned to
            :attr:`branch_lengths` and the output of :meth:`edge_masses`.
        branch_lengths: ``(|E|,)`` branch length ``b_e`` per edge (>= 0).
        root_child_mask: ``(|E|,)`` bool; True for edges descending directly
            from the root.
    """

    tree_identity: str
    leaf_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    branch_lengths: np.ndarray
    root_child_mask: np.ndarray
    # Postorder accumulation plan (private; indexed by node in postorder):
    _n_nodes: int
    _is_leaf: np.ndarray  # (N,) bool
    _leaf_col: np.ndarray  # (N,) int; column in p for a leaf, else -1
    _children: tuple[tuple[int, ...], ...]  # node -> child node indices
    _edge_node_idx: np.ndarray  # (|E|,) int; edge k -> its node's postorder index

    @classmethod
    def from_newick(cls, newick: str, *, tree_identity: str) -> PhyloTree:
        r"""Build a :class:`PhyloTree` from a newick string (or path-read string).

        Branch lengths that are ``None`` (unspecified in the newick) are treated
        as ``0.0`` (a zero-length edge contributes nothing to the tree-Wasserstein
        distance — identical to UniFrac practice).
        """
        root = TreeNode.read([newick])
        nodes = list(root.postorder(include_self=True))  # children strictly before parents
        node_index: dict[int, int] = {id(n): i for i, n in enumerate(nodes)}
        n_nodes = len(nodes)

        children: list[tuple[int, ...]] = [()] * n_nodes
        is_leaf = np.zeros(n_nodes, dtype=bool)
        leaf_col = np.full(n_nodes, -1, dtype=np.int64)
        leaf_ids: list[str] = []
        for i, node in enumerate(nodes):
            children[i] = tuple(node_index[id(c)] for c in node.children)
            if node.is_tip():
                is_leaf[i] = True
                if node.name is None:
                    raise ValueError("PhyloTree.from_newick: encountered an unnamed leaf.")
                leaf_col[i] = len(leaf_ids)
                leaf_ids.append(str(node.name))

        root_idx = node_index[id(root)]
        edge_node_idx = np.array([i for i in range(n_nodes) if i != root_idx], dtype=np.int64)
        branch_lengths = np.array(
            [(nodes[i].length if nodes[i].length is not None else 0.0) for i in edge_node_idx],
            dtype=np.float64,
        )
        edge_ids = tuple(
            (str(nodes[i].name) if nodes[i].name is not None else f"edge{k}")
            for k, i in enumerate(edge_node_idx)
        )
        root_children = set(children[root_idx])
        root_child_mask = np.array([i in root_children for i in edge_node_idx], dtype=bool)

        return cls(
            tree_identity=tree_identity,
            leaf_ids=tuple(leaf_ids),
            edge_ids=edge_ids,
            branch_lengths=branch_lengths,
            root_child_mask=root_child_mask,
            _n_nodes=n_nodes,
            _is_leaf=is_leaf,
            _leaf_col=leaf_col,
            _children=tuple(children),
            _edge_node_idx=edge_node_idx,
        )

    @property
    def n_leaves(self) -> int:
        return len(self.leaf_ids)

    @property
    def n_edges(self) -> int:
        return int(self.branch_lengths.shape[0])

    def edge_masses(self, p: np.ndarray) -> np.ndarray:
        r"""Cumulative mass below each edge: ``p_e = sum_{j in Gamma(e)} p_j``.

        Args:
            p: ``(n_leaves,)`` abundance vector aligned to :attr:`leaf_ids`.

        Returns:
            ``(|E|,)`` per-edge cumulative mass, aligned to :attr:`edge_ids`
            and :attr:`branch_lengths`.
        """
        p = np.asarray(p, dtype=np.float64)
        if p.shape != (self.n_leaves,):
            raise ValueError(
                f"PhyloTree.edge_masses: p has shape {p.shape}, expected ({self.n_leaves},). "
                "Align the abundance vector to PhyloTree.leaf_ids first."
            )
        mass = np.zeros(self._n_nodes, dtype=np.float64)
        for i in range(self._n_nodes):  # postorder: children done before parents
            if self._is_leaf[i]:
                mass[i] = p[self._leaf_col[i]]
            else:
                cs = self._children[i]
                if cs:
                    mass[i] = sum(mass[c] for c in cs)
        return mass[self._edge_node_idx]
