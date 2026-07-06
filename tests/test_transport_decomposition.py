r"""Engine invariant #1 (CI-enforced): the W1 decomposition.

``sum_e b_e*|f_e| == weighted_unifrac(P, Q)`` to numerical tolerance.

Because ``f_e = p_e - q_e``, comparing the engine's own ``sum(w_e)`` to its own
``tree_wasserstein`` is tautological — so the load-bearing check is against an
*independent* oracle, scikit-bio's ``weighted_unifrac(normalized=False)``, plus
a hand-computed expected value on a toy tree.
"""

from __future__ import annotations

import numpy as np
import pytest

from microflow.engine.distance import tree_wasserstein
from microflow.engine.transport import transport_flow
from microflow.engine.tree import PhyloTree

# Toy tree: two clades {A,B} and {C,D}, all branch lengths 1.
#   ((A:1,B:1)X:1,(C:1,D:1)Y:1)root;
# P puts all mass in clade X; Q puts all mass in clade Y.
# Hand computation: every edge moves |0.5| or |1.0| of mass over length 1:
#   |f| over edges A,B,X,C,D,Y = 0.5,0.5,1.0,0.5,0.5,1.0  -> W1 = 4.0
_TOY_NEWICK = "((A:1,B:1)X:1,(C:1,D:1)Y:1)root;"
_EXPECTED_W1 = 4.0


def _toy() -> tuple[PhyloTree, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tree = PhyloTree.from_newick(_TOY_NEWICK, tree_identity="toy")
    assert tree.leaf_ids == ("A", "B", "C", "D")  # postorder tip order

    # Engine input: probability vectors.
    p = np.array([0.5, 0.5, 0.0, 0.0])  # clade X
    q = np.array([0.0, 0.0, 0.5, 0.5])  # clade Y

    # scikit-bio oracle input: count-like vectors.
    # These normalize to the same distributions as p and q.
    p_counts = np.array([1, 1, 0, 0])
    q_counts = np.array([0, 0, 1, 1])

    return tree, p, q, p_counts, q_counts


def test_decomposition_matches_skbio_oracle() -> None:
    tree, p, q, p_counts, q_counts = _toy()
    plan = transport_flow(p, q, tree, source_label="P", target_label="Q")

    from skbio import TreeNode
    from skbio.diversity.beta import weighted_unifrac

    skbio_tree = TreeNode.read([_TOY_NEWICK])
    ref = weighted_unifrac(
        p_counts,
        q_counts,
        taxa=list(tree.leaf_ids),
        tree=skbio_tree,
        normalized=False,
    )

    assert float(ref) == pytest.approx(_EXPECTED_W1, abs=1e-9)
    assert plan.total_w1 == pytest.approx(float(ref), abs=1e-9)


def test_w_e_sums_to_tree_wasserstein() -> None:
    tree, p, q, _, _ = _toy()
    plan = transport_flow(p, q, tree)
    assert float(np.sum(plan.w_e)) == pytest.approx(tree_wasserstein(p, q, tree), abs=1e-12)
    assert float(np.sum(plan.w_e)) == pytest.approx(_EXPECTED_W1, abs=1e-9)
