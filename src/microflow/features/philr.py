r"""PhILR balances — the single phylogeny-aware compositional coordinate.

PhILR (Silverman et al., eLife 2017) is the isometric-log-ratio transform whose
orthonormal basis is the sequential binary partition induced by the tree. For an
internal node ``i`` whose two child clades partition its descendant leaves into
``L+`` (size ``n+``) and ``L-`` (size ``n-``):

.. math::

    y_i = \sqrt{\frac{n^+ n^-}{n^+ + n^-}}\,
          \log \frac{g(p_{L^+})}{g(p_{L^-})}
        = \sqrt{\frac{n^+ n^-}{n^+ + n^-}}\,
          \bigl(\overline{\log p}_{L^+} - \overline{\log p}_{L^-}\bigr),

with ``g`` the geometric mean (so ``log g = mean log``). Each balance is an
interpretable clade-vs-clade log-ratio at a named internal node — the property
CLR lacks and the reason PhILR pairs with the tree-Wasserstein transport flow.

Honest caveat (Calgaro 2020): PhILR is adopted for **interpretability and
tree-coherence, not detection power**; the ``B-CLR`` ablation quantifies whether
the phylogeny buys anything over a plain log-ratio basis. Never claim more power
than per-taxon differential abundance.

Zero handling (A1.1): geometric means need positivity, so zeros are replaced by
``skbio`` multiplicative replacement (``phyloMDA`` DTM shrinkage is the R-only
upgrade, gated behind the Docker R env — ``[NEEDS CHECK]``). The per-node
structural-zero fraction is reported as QC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from skbio import TreeNode
from skbio.stats.composition import multi_replace


@dataclass(frozen=True)
class PhILRResult:
    """PhILR balances + per-node structural-zero QC."""

    balances: np.ndarray  # (n_samples, n_balances)
    node_ids: tuple[str, ...]  # internal-node / balance ids, column order
    sample_ids: tuple[str, ...]
    zero_fraction_per_node: np.ndarray  # (n_balances,) fraction of (sample, leaf-under-node) zeros

    def to_frame(self) -> pd.DataFrame:
        """Return the balances as a ``samples x balances`` DataFrame (classifier input)."""
        return pd.DataFrame(self.balances, index=list(self.sample_ids), columns=list(self.node_ids))


def philr_balances(
    wide_abundance: pd.DataFrame,
    tree_newick: str,
) -> PhILRResult:
    r"""Compute PhILR balances for a ``samples x features`` table on a tree.

    Args:
        wide_abundance: rows = samples, columns = feature ids matching tree tips.
            Renormalized per row before zero replacement.
        tree_newick: newick of the (pruned) tree whose tips are the features.

    Returns:
        :class:`PhILRResult`. One balance per internal node of the bifurcated tree.
    """
    tree = TreeNode.read([tree_newick])
    # Resolve polytomies so every internal node is exactly one clade-vs-clade
    # contrast. scikit-bio's bifurcate is in-place (returns None); stay defensive
    # in case a version returns a new tree.
    _bif = tree.bifurcate()
    if _bif is not None:
        tree = _bif

    tip_names = [str(t.name) for t in tree.tips()]
    sub = wide_abundance.reindex(columns=tip_names, fill_value=0.0).astype(np.float64)
    counts = sub.to_numpy()
    row_sums = counts.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        raise ValueError("philr_balances: a sample has zero total mass over tree tips.")
    comp = counts / row_sums  # closed composition (rows sum 1)
    zero_mask = comp == 0.0  # for per-node zero-fraction QC
    replaced = multi_replace(comp)  # strictly positive (skbio 0.6: was multiplicative_replacement)
    logp = np.log(replaced)  # (n, m)

    col_of_tip = {name: j for j, name in enumerate(tip_names)}

    # Postorder: cache the tip-column indices under each node (children before parents).
    tip_cols_under: dict[int, list[int]] = {}
    nodes = list(tree.postorder(include_self=True))
    node_id = {id(n): i for i, n in enumerate(nodes)}
    for n in nodes:
        if n.is_tip():
            tip_cols_under[node_id[id(n)]] = [col_of_tip[str(n.name)]]
        else:
            cols: list[int] = []
            for c in n.children:
                cols.extend(tip_cols_under[node_id[id(c)]])
            tip_cols_under[node_id[id(n)]] = cols

    balances: list[np.ndarray] = []
    node_ids: list[str] = []
    zero_fracs: list[float] = []
    for k, n in enumerate(nodes):
        if n.is_tip():
            continue
        if len(n.children) != 2:
            raise ValueError(
                f"philr_balances: internal node has {len(n.children)} children after "
                "bifurcate(); expected 2. The tree could not be resolved to bifurcating."
            )
        left, right = n.children
        lcols = tip_cols_under[node_id[id(left)]]
        rcols = tip_cols_under[node_id[id(right)]]
        n_pos, n_neg = len(lcols), len(rcols)
        gate = np.sqrt(n_pos * n_neg / (n_pos + n_neg))
        mean_log_left = logp[:, lcols].mean(axis=1)
        mean_log_right = logp[:, rcols].mean(axis=1)
        balances.append(gate * (mean_log_left - mean_log_right))
        node_ids.append(str(n.name) if n.name is not None else f"balance{k}")
        under = lcols + rcols
        zero_fracs.append(float(zero_mask[:, under].mean()))

    return PhILRResult(
        balances=np.column_stack(balances) if balances else np.empty((len(sub), 0)),
        node_ids=tuple(node_ids),
        sample_ids=tuple(str(s) for s in sub.index),
        zero_fraction_per_node=np.array(zero_fracs, dtype=np.float64),
    )
