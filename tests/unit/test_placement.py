"""Placement: pseudo-tip lineages use the reference's nomenclature."""

import numpy as np
import pandas as pd

from microflow.taxonomy.gtdb import GTDBReference
from microflow.taxonomy.placement import place_lineages
from microflow.tree.core import Tree

R226 = {
    "GCF_1": [
        "d__Bacteria",
        "p__Bacillota_A",
        "c__Clostridia",
        "o__Lachnospirales",
        "f__Lachnospiraceae",
        "g__Blautia_A",
        "s__Blautia_A obeum",
    ],
    "GCF_2": [
        "d__Bacteria",
        "p__Bacillota_A",
        "c__Clostridia",
        "o__Lachnospirales",
        "f__Lachnospiraceae",
        "g__Blautia_A",
        "s__Blautia_A wexlerae",
    ],
    "GCF_3": [
        "d__Bacteria",
        "p__Bacteroidota",
        "c__Bacteroidia",
        "o__Bacteroidales",
        "f__Bacteroidaceae",
        "g__Bacteroides",
        "s__Bacteroides fragilis",
    ],
}


def _reference() -> GTDBReference:
    # root(0) -> clade(1) -> GCF_1(2), GCF_2(3); root -> GCF_3(4)
    t = Tree.from_parent(
        [-1, 0, 1, 1, 0], [0.0, 1.0, 0.5, 0.5, 2.0], ["", "", "GCF_1", "GCF_2", "GCF_3"]
    )
    leaf = {str(t.name[v]): int(v) for v in t.tip_nodes}
    sp = {lin[6]: acc for acc, lin in R226.items()}
    return GTDBReference("226", t, leaf, sp, R226, 1.0, False)


def test_pseudo_tip_takes_reference_names_for_higher_ranks():
    ref = _reference()
    old = "d__Bacteria;p__Firmicutes_A;c__Clostridia;o__Lachnospirales;f__Lachnospiraceae;g__Blautia_A;s__"
    feats = pd.DataFrame(
        {"feature_id": ["sgb_old", "sgb_known"], "gtdb_lineage": [old, ";".join(R226["GCF_3"])]}
    )
    pl = place_lineages(ref, feats)
    tab = pl.table.set_index("feature_id")
    assert tab.loc["sgb_old", "resolved_rank"] == "genus"
    i = list(pl.tip_names).index(tab.loc["sgb_old", "tip"])
    lin = list(pl.tip_lineage[i])
    assert lin[1] == "p__Bacillota_A"  # reference name, not the input's r207 name
    assert lin[5] == "g__Blautia_A" and lin[6] == ""
    phyla = {row[1] for row in pl.tip_lineage}
    assert "p__Firmicutes_A" not in phyla
    assert np.isclose(pl.tree.length.sum(), 1.0 + 2.0)  # pruned to the two used targets
