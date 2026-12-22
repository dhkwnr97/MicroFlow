"""Place profile features onto the reference tree and build the analysis tree.

Each feature (a species, SGB, genus, ...) receives a *target node* in the
reference tree:

* a species-representative leaf when the species is known;
* otherwise the MRCA of the deepest resolvable taxon (genus, family, ...).

A target that is an internal node receives a zero-length pseudo-tip
("pendant of length 0").  Mass placed there contributes to every edge above the
taxon's MRCA and to none inside it, which is the only placement that neither
invents nor discards phylogenetic resolution.  Features sharing a target are
summed into one analysis tip.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from microflow.taxonomy.gtdb import RANK_NAMES, GTDBReference
from microflow.tree.core import Tree


@dataclass
class Placement:
    """Result of placing features onto a reference.

    table: one row per input feature with columns
        feature_id, target_node, resolved_rank, method, tip (analysis tip label or '')
    tree:  analysis tree (pruned reference + pseudo-tips), DFS preorder
    tip_lineage: (n_tips x 7) array of rank names for each analysis tip
    """

    table: pd.DataFrame
    tree: Tree
    tip_lineage: np.ndarray
    reference_release: str
    genus_candidates: dict[int, set[str]] = field(default_factory=dict)

    @property
    def tip_names(self) -> np.ndarray:
        return self.tree.tip_names

    def aggregate(self, X: np.ndarray, feature_ids: list[str] | np.ndarray) -> np.ndarray:
        """Sum feature columns of X (samples x features) into analysis tips (samples x tips).

        Unplaced features are dropped; callers report the placed mass fraction.
        """
        fid = pd.Index(np.asarray(feature_ids, dtype=object))
        t = self.table.set_index("feature_id")
        tip_of = t.reindex(fid)["tip"].fillna("").to_numpy()
        tip_pos = {name: i for i, name in enumerate(self.tree.tip_names)}
        cols = np.array([tip_pos.get(n, -1) for n in tip_of])
        ok = cols >= 0
        out = np.zeros((X.shape[0], self.tree.n_tips))
        # scatter-add columns
        np.add.at(out.T, cols[ok], np.asarray(X, dtype=float)[:, ok].T)
        return out


def place_lineages(
    ref: GTDBReference,
    features: pd.DataFrame,
    *,
    lineage_col: str = "gtdb_lineage",
    method_col: str | None = None,
) -> Placement:
    """Place features given GTDB-style lineages (7 ranks, rank-prefixed names).

    features: DataFrame with columns ``feature_id`` and ``lineage_col`` holding a
    list of 7 names or a lineage string.
    """
    from microflow.taxonomy.gtdb import parse_lineage

    rows = []
    for fid, lin, meth in zip(
        features["feature_id"],
        features[lineage_col],
        features[method_col] if method_col else ["gtdb_lineage"] * len(features),
        strict=True,
    ):
        lin = parse_lineage(lin) if isinstance(lin, str) else list(lin)
        hit = ref.node_for_lineage(lin)
        if hit is None:
            rows.append((fid, -1, "", "unplaced", lin))
        else:
            rows.append((fid, int(hit[0]), hit[1], meth, lin))
    tab = pd.DataFrame(
        rows, columns=["feature_id", "target_node", "resolved_rank", "method", "lineage"]
    )
    return build_analysis_tree(ref, tab)


def build_analysis_tree(ref: GTDBReference, tab: pd.DataFrame) -> Placement:
    T = ref.tree
    targets = np.unique(tab.loc[tab.target_node >= 0, "target_node"].to_numpy(dtype=np.int64))
    is_leaf = T.is_tip[targets]
    internal = targets[~is_leaf]
    # augment: one pseudo-tip (length 0) under each internal target
    parent = np.concatenate([T.parent, internal])
    length = np.concatenate([T.length, np.zeros(internal.size)])
    pseudo_names = np.array(
        [f"@{T.name[v]}#{v}" if T.name[v] else f"@node{v}" for v in internal], dtype=object
    )
    name = np.concatenate([T.name.astype(object), pseudo_names])
    aug = Tree.from_parent(parent, length, name)
    # map old indices -> new (from_parent reorders): recover through names of leaves/pseudo
    # Build tip label per target: leaf accession, or pseudo label
    target_label = {}
    for v in targets[is_leaf]:
        target_label[int(v)] = str(T.name[v])
    for v, nm in zip(internal, pseudo_names, strict=True):
        target_label[int(v)] = str(nm)
    pos = {str(nm): i for i, nm in enumerate(aug.name) if aug.is_tip[i]}
    keep = np.array([pos[target_label[int(v)]] for v in targets], dtype=np.int64)
    tree, _ = aug.prune(keep)
    tab = tab.copy()
    tab["tip"] = [target_label.get(int(v), "") if v >= 0 else "" for v in tab.target_node]
    # lineage per analysis tip: the (resolved part of the) feature lineage; for a
    # leaf target use the representative's full lineage
    tip_lin = {}
    acc2lin = ref.rep_lineage
    for _, r in tab[tab.target_node >= 0].iterrows():
        label = r.tip
        if label in tip_lin:
            continue
        if label in acc2lin:
            tip_lin[label] = list(acc2lin[label])
        else:
            # Pseudo-tip (resolved above species): take the higher ranks from the
            # *reference*, so that inputs written with older GTDB names (e.g. r207
            # "Firmicutes_A") get the reference's names ("Bacillota_A") and the taxon
            # hierarchy has one name per clade.  The resolved taxon itself is
            # identical in both by construction (node_for_lineage matched it).
            k = RANK_NAMES.index(r.resolved_rank)
            lin = list(r.lineage)
            leaves = ref.taxon_leaves(lin[k]) if lin[k] else np.array([], dtype=np.int64)
            ref_lin = None
            for leaf in leaves[:50]:
                cand = acc2lin.get(str(T.name[leaf]))
                if cand is not None and cand[k] == lin[k]:
                    ref_lin = list(cand)
                    break
            src = ref_lin if ref_lin is not None else lin
            tip_lin[label] = [src[i] if i <= k else "" for i in range(7)]
    tip_lineage = np.array([tip_lin[str(n)] for n in tree.tip_names], dtype=object)
    candidates = {}
    for i, lin in enumerate(tip_lineage):
        if lin[5]:
            continue
        taxon = next((name for name in reversed(lin[:5]) if name), None)
        if taxon:
            candidates[i] = {acc2lin[str(T.name[v])][5] for v in ref.taxon_leaves(taxon)}
    return Placement(tab, tree, tip_lineage, ref.release, candidates)
