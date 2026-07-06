r"""The closed-form transport-plan biomarker engine (the core contribution).

On a tree the Wasserstein-1 optimal *coupling* need not be unique, but the net
signed mass crossing each edge **is** uniquely determined by mass conservation:

.. math::

    f_e = p_e - q_e = P(\Gamma(e)) - Q(\Gamma(e)).

``f_e > 0`` means the lineage below edge ``e`` is enriched in ``P`` (the source,
e.g. case) relative to ``Q`` (the target, e.g. control); ``f_e < 0`` depleted.
The distance decomposes into per-lineage contributions:
``W_1^T = sum_e b_e*|f_e|``, ``w_e = b_e*|f_e|``.

We report ``f_e`` (unique), **never** a transport coupling ``pi`` (non-unique;
``v6_03 §2.4`` A2.3). The engine asserts its own two correctness invariants
(decomposition implicitly via ``w_e``; conservation explicitly here); a failure
is a correctness bug, not something to paper over
(``.claude/rules/transport-engine.md``).
"""

from __future__ import annotations

import numpy as np

from microflow.concepts.transport import TransportPlan
from microflow.engine.tree import PhyloTree

# Inputs are relative-abundance means (each closed to 1), so the root-children
# edge flows must sum to ~0. A larger residual means the inputs were not closed
# (engine misuse) or the tree's root-child mask is wrong (engine bug).
_CLOSURE_ATOL: float = 1e-6
_CONSERVATION_ATOL: float = 1e-8


class TransportEngineError(RuntimeError):
    """Raised when an engine correctness invariant is violated."""


def transport_flow(
    p_source: np.ndarray,
    q_target: np.ndarray,
    tree: PhyloTree,
    *,
    source_label: str = "case",
    target_label: str = "control",
    clade_names: tuple[str | None, ...] | None = None,
    descendant_genera: tuple[tuple[str, ...], ...] | None = None,
) -> TransportPlan:
    r"""Compute the uniquely-determined per-edge transport flow ``f_e``.

    Args:
        p_source: ``(n_leaves,)`` mean relative abundance of the source community
            (e.g. case mean), aligned to ``tree.leaf_ids``; should sum to 1.
        q_target: ``(n_leaves,)`` mean relative abundance of the target community
            (e.g. control mean), aligned to ``tree.leaf_ids``; should sum to 1.
        tree: the phylogenetic tree.
        source_label, target_label: labels fixing the sign convention
            (``f_e > 0`` favors ``source_label``).
        clade_names, descendant_genera: optional per-edge taxonomic annotation.

    Returns:
        A :class:`TransportPlan` with ``f_e``, ``b_e``, ``w_e = b_e*|f_e|``, and
        the root-child mask. ``plan.total_w1`` is the tree-Wasserstein distance.

    Raises:
        TransportEngineError: if the inputs are not closed compositions, or if
            the mass-conservation invariant ``sum_{root-children} f_e = 0`` is
            violated (a tree-construction bug).
    """
    p = np.asarray(p_source, dtype=np.float64)
    q = np.asarray(q_target, dtype=np.float64)
    for name, v in (("p_source", p), ("q_target", q)):
        total = float(v.sum())
        if abs(total - 1.0) > _CLOSURE_ATOL:
            raise TransportEngineError(
                f"transport_flow: {name} must be a closed composition (sum to 1), "
                f"got sum={total!r}. Pass mean relative abundances, not counts."
            )

    p_e = tree.edge_masses(p)
    q_e = tree.edge_masses(q)
    f = p_e - q_e
    w = tree.branch_lengths * np.abs(f)

    # Engine self-check: mass conservation / compositional consistency.
    residual = float(abs(np.sum(f[tree.root_child_mask])))
    if residual > _CONSERVATION_ATOL:
        raise TransportEngineError(
            f"flow conservation violated: |sum_(root-children) f_e| = {residual:.3e} "
            f"(must be ~0). This indicates a tree-construction bug."
        )

    return TransportPlan(
        edge_ids=tree.edge_ids,
        f_e=f,
        b_e=tree.branch_lengths,
        w_e=w,
        root_child_mask=tree.root_child_mask,
        source_label=source_label,
        target_label=target_label,
        tree_identity=tree.tree_identity,
        unifrac_alpha=1.0,
        normalized=False,
        clade_names=clade_names,
        descendant_genera=descendant_genera,
    )
