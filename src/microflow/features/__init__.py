"""Compositional feature coordinates for the downstream classifier.

PhILR balances (Silverman 2017) are the **single** feature coordinate system:
isometric-log-ratio coordinates whose orthonormal basis is the sequential
binary partition induced by the phylogenetic tree. Each balance is an
interpretable clade-vs-clade log-ratio at an internal node, which pairs
naturally with the tree-Wasserstein transport flow (both are node/edge-level
and phylogenetically named).

CLR is **not** a parallel feature here — it is retained only as the ``B-CLR``
ablation control (it spans the same log-ratio tangent space as PhILR, so
concatenating both is redundant). See ``concepts/transforms.py:CLRTransformed``.

Honest caveat (Calgaro 2020): PhILR is adopted for interpretability and
tree-coherence, **not** for higher detection power. The ``B-CLR`` ablation
quantifies this.

Modules:
    philr: tree-induced ilr balances + per-node structural-zero QC.
"""

from __future__ import annotations

from microflow.features.philr import PhILRResult, philr_balances

__all__ = ["PhILRResult", "philr_balances"]
