r"""Human-readable clade labels for transport-plan edges.

The engine identifies each edge by its GTDB internal-node label, which for most
internal nodes is only a bootstrap-support value (``"100"``, ``"90.0"``) -- the
reason ``fig4_biomarkers.png`` shows ``0.0`` / ``8.0`` / ``60.0`` on its y-axis.
This module derives, per edge (aligned to :attr:`PhyloTree.edge_ids`), a readable
Latin label from the edge's *descendant tips*:

  * a leaf edge                         -> its species name (already readable);
  * an internal edge whose own GTDB label carries a rank token
    (``...:f__Bacteroidaceae``)        -> that token + descendant species count;
  * an unnamed internal edge (``"100"``) -> nearest **ancestor** rank token plus
    a short list of example descendant species.

It consumes only the :class:`PhyloTree` the engine already built (the *pruned*
tree the plan was computed on), so labels are exactly aligned to the plan's edge
order -- no fragile re-keying of saved files. Pass the result straight to
:func:`microflow.engine.biomarkers.transport_biomarkers` as ``clade_names=``.

Pure stdlib + the engine's own tree object; no torch/GPU (CPU engine rule).
"""

from __future__ import annotations

import re

from microflow.engine.tree import PhyloTree

# GTDB rank prefixes: d__ p__ c__ o__ f__ g__ s__ . Internal labels look like
# "100:f__Lachnospiraceae" or "f__Lachnospiraceae"; we take the most specific
# (last) token present.
_RANK_TOKEN = re.compile(r"[dpcofgs]__[A-Za-z0-9_.\-\[\]]+")


def _taxon_of(label: str | None) -> str | None:
    """Return the most specific GTDB rank token in ``label`` (or None)."""
    if not label:
        return None
    hits = _RANK_TOKEN.findall(str(label))
    return hits[-1] if hits else None


def clade_labels(tree: PhyloTree, *, max_examples: int = 3) -> tuple[str, ...]:
    r"""Readable label per edge, aligned 1:1 to ``tree.edge_ids``.

    Args:
        tree: the (pruned) :class:`PhyloTree` the transport plan was built on.
        max_examples: example descendant species to list for an unnamed clade.

    Returns:
        ``tuple`` of length ``tree.n_edges`` suitable for
        ``transport_biomarkers(..., clade_names=clade_labels(tree))``.

    Example labels:
        ``"Fusobacterium_nucleatum"`` (leaf),
        ``"f__Peptoniphilaceae (14 spp.)"`` (named internal edge),
        ``"o__Lachnospirales ⊃ unnamed clade (6 spp.: Roseburia_..., +5)"``.
    """
    n_nodes = tree._n_nodes
    children = tree._children
    is_leaf = tree._is_leaf
    leaf_col = tree._leaf_col
    leaves = tree.leaf_ids
    edge_node = tree._edge_node_idx
    edge_ids = tree.edge_ids

    # node index -> edge index (inverse of _edge_node_idx); the root has no edge.
    edge_of_node = {int(node): k for k, node in enumerate(edge_node)}
    # parent pointers (postorder guarantees children precede parents).
    parent = [-1] * n_nodes
    for i in range(n_nodes):
        for c in children[i]:
            parent[int(c)] = i

    # One postorder pass: descendant-species count + up to max_examples names.
    count = [0] * n_nodes
    examples: list[list[str]] = [[] for _ in range(n_nodes)]
    for i in range(n_nodes):
        if is_leaf[i]:
            count[i] = 1
            examples[i] = [str(leaves[int(leaf_col[i])])]
        else:
            tot = 0
            ex: list[str] = []
            for c in children[i]:
                tot += count[int(c)]
                if len(ex) < max_examples:
                    ex.extend(examples[int(c)][: max_examples - len(ex)])
            count[i] = tot
            examples[i] = ex

    def _ancestor_taxon(node: int) -> str | None:
        p = parent[node]
        while p != -1:
            k = edge_of_node.get(p)
            tok = _taxon_of(edge_ids[k]) if k is not None else None
            if tok:
                return tok
            p = parent[p]
        return None

    labels: list[str] = []
    for k, node in enumerate(edge_node):
        node = int(node)
        if is_leaf[node]:
            labels.append(str(leaves[int(leaf_col[node])]))
            continue
        c = count[node]
        own = _taxon_of(edge_ids[k])
        if own:
            labels.append(f"{own} ({c} spp.)")
            continue
        ex = examples[node][:max_examples]
        more = c - len(ex)
        ex_str = ", ".join(ex) + (f", +{more}" if more > 0 else "")
        anc = _ancestor_taxon(node)
        stem = f"{anc} ⊃ " if anc else ""
        labels.append(f"{stem}unnamed clade ({c} spp.: {ex_str})")
    return tuple(labels)
