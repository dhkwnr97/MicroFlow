r"""Tree-Wasserstein distance = unnormalized weighted UniFrac (alpha = 1).

For two communities ``P, Q`` as mass on the leaves of a rooted tree
``T = (V, E, b)``, the Wasserstein-1 distance under the tree-geodesic ground
metric has the closed form (Kantorovich-Rubinstein on trees; Indyk-Thaper 2003;
Le et al. NeurIPS 2019; = weighted UniFrac, Evans & Matsen 2012):

.. math::

    W_1^T(P, Q) = \sum_{e \in E} b_e \, |p_e - q_e|.

This is **exact** for the tree ground metric (the only approximation is the tree
itself). It is the *unnormalized* weighted UniFrac: there is no
``sum_e b_e (p_e + q_e)`` denominator. The normalized generalized-UniFrac form
would break the per-edge decomposition ``W1 = sum_e b_e*|f_e|`` (see
``microflow.engine.transport``), so the engine never normalizes.
"""

from __future__ import annotations

import numpy as np

from microflow.concepts.transport import TreeOTDistance
from microflow.engine.tree import PhyloTree


def tree_wasserstein(p: np.ndarray, q: np.ndarray, tree: PhyloTree) -> float:
    r"""The tree-Wasserstein (= unnormalized weighted-UniFrac, alpha=1) distance.

    Args:
        p, q: ``(n_leaves,)`` abundance vectors aligned to ``tree.leaf_ids``.
            Each should be a closed composition (sum to 1); the distance is
            still well-defined otherwise but only closed inputs give the
            mass-conservation invariant downstream.
        tree: the phylogenetic tree.

    Returns:
        ``W_1^T(P, Q) = sum_e b_e * |p_e - q_e|``.
    """
    p_e = tree.edge_masses(p)
    q_e = tree.edge_masses(q)
    return float(np.sum(tree.branch_lengths * np.abs(p_e - q_e)))


def tree_wasserstein_matrix(
    abundance: np.ndarray,
    tree: PhyloTree,
    *,
    sample_ids: tuple[str, ...],
) -> TreeOTDistance:
    r"""Pairwise tree-Wasserstein distance matrix over the rows of ``abundance``.

    Args:
        abundance: ``(n, n_leaves)`` matrix; row ``i`` is sample ``i`` aligned to
            ``tree.leaf_ids``.
        tree: the phylogenetic tree.
        sample_ids: ``(n,)`` identifiers matching the rows of ``abundance``.

    Returns:
        A :class:`TreeOTDistance` (unnormalized, alpha=1) of shape ``(n, n)``.

    Note:
        Computed via per-sample edge masses then weighted L1 between every pair.
        :math:`O(n^2 |E|)`; fine for the n <= ~2000 regime. Vectorize with a
        sparse edge-incidence matrix if larger.
    """
    n = abundance.shape[0]
    if len(sample_ids) != n:
        raise ValueError(f"tree_wasserstein_matrix: len(sample_ids)={len(sample_ids)} != n={n}.")
    edge_mass = np.vstack([tree.edge_masses(abundance[i]) for i in range(n)])  # (n, |E|)
    b = tree.branch_lengths
    d = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dij = float(np.sum(b * np.abs(edge_mass[i] - edge_mass[j])))
            d[i, j] = d[j, i] = dij
    return TreeOTDistance(
        sample_ids=tuple(sample_ids),
        distances=d,
        tree_identity=tree.tree_identity,
        unifrac_alpha=1.0,
        normalized=False,
    )
