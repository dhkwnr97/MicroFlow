r"""Engine invariant #2 (CI-enforced): mass conservation / compositional closure.

``sum_{e in root-children} f_e == 0`` because the root-child subtrees partition
all leaves and both ``P`` and ``Q`` sum to 1. A result reporting "all clades
increased" has violated this — at least one lineage must go up and one down.
"""

from __future__ import annotations

import numpy as np
import pytest

from microflow.engine.transport import TransportEngineError, transport_flow
from microflow.engine.tree import PhyloTree

_TOY_NEWICK = "((A:1,B:1)X:1,(C:1,D:1)Y:1)root;"


def _toy() -> tuple[PhyloTree, np.ndarray, np.ndarray]:
    tree = PhyloTree.from_newick(_TOY_NEWICK, tree_identity="toy")
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.5, 0.5])
    return tree, p, q


def test_root_children_flow_sums_to_zero() -> None:
    tree, p, q = _toy()
    plan = transport_flow(p, q, tree)
    root_child_flow = float(np.sum(plan.f_e[plan.root_child_mask]))
    assert root_child_flow == pytest.approx(0.0, abs=1e-12)
    assert plan.conservation_residual == pytest.approx(0.0, abs=1e-12)


def test_all_clades_increased_is_impossible() -> None:
    # Compositional consequence: signed flows must be mixed (some +, some -).
    tree, p, q = _toy()
    plan = transport_flow(p, q, tree)
    assert float(plan.f_e.min()) < 0.0
    assert float(plan.f_e.max()) > 0.0


def test_non_closed_input_is_rejected() -> None:
    # The engine refuses counts / unnormalized inputs (would break conservation).
    tree, _p, _q = _toy()
    counts = np.array([5.0, 5.0, 0.0, 0.0])  # sums to 10, not 1
    q = np.array([0.0, 0.0, 0.5, 0.5])
    with pytest.raises(TransportEngineError):
        transport_flow(counts, q, tree)
