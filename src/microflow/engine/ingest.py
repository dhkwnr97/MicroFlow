r"""Ingest an ``(abundance table, tree)`` pair into the engine's aligned form.

The engine consumes a feature table whose columns are exactly the leaves of the
phylogenetic tree, in the tree's leaf order, with each sample a closed
composition. Real tables never match a reference tree exactly: some observed
features are absent from the tree (placement failures) and some tree leaves are
unobserved. This module:

  1. intersects observed features with tree tips,
  2. **prunes** (scikit-bio ``shear``) the tree to the observed leaves — shear
     merges branch lengths of collapsed internal edges, so the tree-Wasserstein
     geometry of the retained leaves is preserved,
  3. reorders the abundance to the pruned tree's leaf order,
  4. **renormalizes** each sample to sum to 1 after dropping unplaced features
     (so the mass-conservation invariant still holds), and
  5. reports placement QC (the failure rate — identical exposure to existing
     UniFrac practice; ``v6_03 §2.5`` A2.1).

This is the shotgun ``align_to_gtdb`` / 16S ``align_to_greengenes2`` operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO

import numpy as np
import pandas as pd
from skbio import TreeNode

from microflow.engine.tree import PhyloTree


@dataclass(frozen=True)
class AlignmentQC:
    """Placement QC for an ``(abundance, tree)`` alignment."""

    n_observed_features: int
    n_placed_features: int
    n_unplaced_features: int
    placement_failure_rate: float
    n_tree_leaves_unobserved: int
    unplaced_feature_ids: tuple[str, ...]


@dataclass(frozen=True)
class AlignedAbundance:
    """Engine-ready ``(abundance, pruned tree)`` pair."""

    abundance: np.ndarray  # (n_samples, n_leaves), rows sum to 1, leaf order = tree.leaf_ids
    sample_ids: tuple[str, ...]
    tree: PhyloTree
    qc: AlignmentQC
    pruned_newick: str  # newick of the pruned tree (only placed leaves); pass to PhILR, not the original


def align_to_tree(
    wide_abundance: pd.DataFrame,
    tree_newick: str,
    *,
    tree_identity: str,
    min_features: int = 2,
) -> AlignedAbundance:
    r"""Align a wide ``samples x features`` table to a phylogenetic tree.

    Args:
        wide_abundance: rows = samples (index), columns = feature ids. Values are
            counts or relative abundances; they are renormalized per row.
        tree_newick: newick string of the reference tree (Greengenes2 / GTDB).
        tree_identity: tree version/release tag, stored on the pruned tree.
        min_features: minimum shared features required (else the alignment is
            degenerate).

    Returns:
        :class:`AlignedAbundance` with a row-normalized matrix aligned to the
        pruned tree's leaf order, plus placement QC.

    Raises:
        ValueError: fewer than ``min_features`` shared features, or a sample
            with zero total mass over the placed features.
    """
    full_tree = TreeNode.read([tree_newick])
    tip_names = {str(t.name) for t in full_tree.tips()}
    observed = [str(c) for c in wide_abundance.columns]
    shared = [f for f in observed if f in tip_names]
    unplaced = [f for f in observed if f not in tip_names]

    if len(shared) < min_features:
        raise ValueError(
            f"align_to_tree: only {len(shared)} features overlap the tree "
            f"(need >= {min_features}). Check that feature ids match tree leaf labels "
            f"(e.g. GTDB representative-genome accessions)."
        )

    # Prune the tree to the shared leaves (shear merges collapsed branch lengths).
    sheared = full_tree.shear(set(shared))
    buf = StringIO()
    sheared.write(buf, format="newick")
    pruned = PhyloTree.from_newick(buf.getvalue(), tree_identity=tree_identity)

    # Reorder columns to the pruned tree's leaf order; renormalize rows.
    sub = wide_abundance.reindex(columns=list(pruned.leaf_ids), fill_value=0.0).astype(np.float64)
    row_sums = sub.to_numpy().sum(axis=1)
    if (row_sums <= 0.0).any():
        bad = [sid for sid, s in zip(sub.index, row_sums, strict=True) if s <= 0.0]
        raise ValueError(
            f"align_to_tree: {len(bad)} sample(s) have zero mass over placed features: {bad[:5]}..."
        )
    normalized = sub.to_numpy() / row_sums[:, None]

    n_obs = len(observed)
    qc = AlignmentQC(
        n_observed_features=n_obs,
        n_placed_features=len(shared),
        n_unplaced_features=len(unplaced),
        placement_failure_rate=(len(unplaced) / n_obs) if n_obs else 0.0,
        n_tree_leaves_unobserved=len(tip_names) - len(shared),
        unplaced_feature_ids=tuple(unplaced),
    )
    return AlignedAbundance(
        abundance=normalized,
        sample_ids=tuple(str(s) for s in sub.index),
        tree=pruned,
        qc=qc,
        pruned_newick=buf.getvalue(),
    )
