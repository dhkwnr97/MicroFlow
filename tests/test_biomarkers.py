r"""Transport-plan biomarker engine: planted-signal recovery + FDR sanity."""

from __future__ import annotations

import numpy as np

from microflow.engine.biomarkers import (
    benjamini_hochberg,
    transport_biomarkers,
)
from microflow.engine.tree import PhyloTree

_TOY_NEWICK = "((A:1,B:1)X:1,(C:1,D:1)Y:1)root;"


def _planted_dataset(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, PhyloTree]:
    """Two cohorts; cases enriched in clade X (A,B), controls in clade Y (C,D)."""
    tree = PhyloTree.from_newick(_TOY_NEWICK, tree_identity="toy")
    assert tree.leaf_ids == ("A", "B", "C", "D")
    rng = np.random.default_rng(seed)
    rows, case, cohort = [], [], []
    for ch in ("c1", "c2"):
        for _ in range(15):  # case: mass in X
            v = rng.dirichlet([8, 8, 2, 2])
            rows.append(v)
            case.append(True)
            cohort.append(ch)
        for _ in range(15):  # control: mass in Y
            v = rng.dirichlet([2, 2, 8, 8])
            rows.append(v)
            case.append(False)
            cohort.append(ch)
    return np.array(rows), np.array(case), np.array(cohort), tree


def test_planted_clade_is_recovered_and_significant() -> None:
    abundance, case_mask, cohorts, tree = _planted_dataset()
    res = transport_biomarkers(abundance, case_mask, cohorts, tree, n_perm=499, seed=1)
    frame = res.to_frame()

    # Edge "X" (clade {A,B}) is enriched in cases: f_e > 0 and BH-significant.
    x = frame.set_index("edge_id").loc["X"]
    assert x["f_e"] > 0.0
    assert x["direction"] == "up_in_case"
    assert x["bh_q"] < 0.05
    # "Y" (clade {C,D}) is depleted in cases: f_e < 0.
    y = frame.set_index("edge_id").loc["Y"]
    assert y["f_e"] < 0.0


def test_perm_p_and_bh_q_are_well_formed() -> None:
    abundance, case_mask, cohorts, tree = _planted_dataset()
    res = transport_biomarkers(abundance, case_mask, cohorts, tree, n_perm=199, seed=2)
    assert np.all((res.perm_p > 0.0) & (res.perm_p <= 1.0))  # +1 smoothing => never 0
    assert np.all((res.bh_q >= 0.0) & (res.bh_q <= 1.0))
    assert res.perm_p.shape == res.bh_q.shape == (tree.n_edges,)


def test_benjamini_hochberg_is_monotone() -> None:
    p = np.array([0.001, 0.2, 0.04, 0.9, 0.01])
    q = benjamini_hochberg(p)
    # q preserves the p-ordering and is bounded in [0, 1].
    assert np.all(np.argsort(p) == np.argsort(q))
    assert q.min() >= 0.0 and q.max() <= 1.0
