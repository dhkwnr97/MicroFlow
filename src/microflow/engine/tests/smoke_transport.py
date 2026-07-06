r"""Runnable engine smoke: the two closed-form invariants on a toy tree.

Invoked by the ``verify-pipeline`` skill (step 4):

    uv run python -m microflow.engine.tests.smoke_transport

Asserts, on a 4-leaf toy tree:
  1. decomposition:  sum_e b_e*|f_e| == weighted_unifrac(P, Q)   (vs scikit-bio)
  2. conservation:   sum_{root-children} f_e == 0

Exits 0 on success (prints a one-line PASS), non-zero on any failure. This is a
correctness gate for the shipped contribution, not a style check.
"""

from __future__ import annotations

import sys

import numpy as np

from microflow.engine.distance import tree_wasserstein
from microflow.engine.transport import transport_flow
from microflow.engine.tree import PhyloTree

_TOY_NEWICK = "((A:1,B:1)X:1,(C:1,D:1)Y:1)root;"
_EXPECTED_W1 = 4.0
_ATOL = 1e-9


def main() -> int:
    tree = PhyloTree.from_newick(_TOY_NEWICK, tree_identity="toy")
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.5, 0.5])
    plan = transport_flow(p, q, tree, source_label="P", target_label="Q")

    # Invariant 1 — decomposition vs the scikit-bio oracle.
    w1_engine = float(np.sum(plan.w_e))
    if abs(w1_engine - tree_wasserstein(p, q, tree)) > _ATOL:
        print("[smoke_transport] FAIL: w_e does not sum to tree_wasserstein")
        return 1
    try:
        from skbio import TreeNode
        from skbio.diversity.beta import weighted_unifrac

        skbio_tree = TreeNode.read([_TOY_NEWICK])
        taxa = list(tree.leaf_ids)

        # Use integer counts for the scikit-bio oracle.
        # The engine uses closed relative abundances, but scikit-bio's UniFrac API
        # is count-oriented and may behave unexpectedly on fractional toy vectors.
        p_counts = np.array([1, 1, 0, 0], dtype=np.int64)
        q_counts = np.array([0, 0, 1, 1], dtype=np.int64)

        ref_float = float(
            weighted_unifrac(
                p,
                q,
                taxa=taxa,
                tree=skbio_tree,
                normalized=False,
                validate=True,
            )
        )
        ref = float(
            weighted_unifrac(
                p_counts,
                q_counts,
                taxa=taxa,
                tree=skbio_tree,
                normalized=False,
                validate=True,
            )
        )

        if abs(w1_engine - ref) > _ATOL:
            print("[smoke_transport] DEBUG")
            print("  leaf_ids:", tree.leaf_ids)
            print("  taxa:", taxa)
            print("  skbio tips:", [tip.name for tip in skbio_tree.tips()])
            print("  p:", p, "sum=", float(np.sum(p)))
            print("  q:", q, "sum=", float(np.sum(q)))
            print("  p_counts:", p_counts, "sum=", int(np.sum(p_counts)))
            print("  q_counts:", q_counts, "sum=", int(np.sum(q_counts)))
            print("  edge_ids:", tree.edge_ids)
            print("  branch_lengths:", tree.branch_lengths)
            print("  root_child_mask:", tree.root_child_mask)
            print("  p_edge:", tree.edge_masses(p))
            print("  q_edge:", tree.edge_masses(q))
            print("  f_edge:", tree.edge_masses(p) - tree.edge_masses(q))
            print("  w_edge:", tree.branch_lengths * np.abs(tree.edge_masses(p) - tree.edge_masses(q)))
            print("  w1_engine:", w1_engine)
            print("  tree_wasserstein:", tree_wasserstein(p, q, tree))
            print("  skbio oracle from float p/q:", ref_float)
            print("  skbio oracle from integer counts:", ref)
            print(f"[smoke_transport] FAIL: decomposition {w1_engine} != skbio oracle {ref}")
            return 1
    except ImportError:
        print("[smoke_transport] NOTE: scikit-bio oracle unavailable; skipped cross-check")

    if abs(w1_engine - _EXPECTED_W1) > _ATOL:
        print(f"[smoke_transport] FAIL: W1={w1_engine} != expected {_EXPECTED_W1}")
        return 1

    # Invariant 2 — mass conservation.
    if plan.conservation_residual > 1e-12:
        print(f"[smoke_transport] FAIL: conservation residual {plan.conservation_residual:.3e} > 0")
        return 1

    print(
        f"[smoke_transport] PASS: W1={w1_engine:.6f}, conservation_residual={plan.conservation_residual:.2e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
