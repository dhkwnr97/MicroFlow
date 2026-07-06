"""The closed-form phylogenetic transport-plan engine — MicroFlow's contribution.

This subpackage is **CPU, closed-form, and needs no training**. It computes the
tree-Wasserstein (= weighted-UniFrac, alpha=1, *unnormalized*) distance between
two communities on a phylogenetic tree, and reads out the uniquely-determined
per-edge transport flow ``f_e = p_e - q_e`` that names which evolutionary
lineages move between health and disease.

Modules:
    tree:        PhyloTree loader + postorder edge-mass accumulation.
    ingest:      ``(abundance, tree)`` alignment / pruning + placement QC.
    distance:    tree_wasserstein (unnormalized weighted UniFrac).
    transport:   per-edge flow f_e + the two CI-enforced invariants.
    biomarkers:  within-cohort stratified permutation test + BH; ranked clades.
    gromov:      (optional) Gromov-Wasserstein / FGW cross-modality bridge.

Hard rule (``.claude/rules/transport-engine.md``): **no torch / GPU in this
path**. The engine uses only numpy / scipy / scikit-bio. The decomposition
identity ``sum_e b_e*|f_e| == weighted_unifrac(P, Q)`` and the conservation
identity ``sum_{root-children} f_e == 0`` are load-bearing and CI-enforced.
"""

from __future__ import annotations

from microflow.engine.biomarkers import (
    BiomarkerResult,
    benjamini_hochberg,
    permute_within_cohort,
    topk_edge_jaccard,
    transport_biomarkers,
)
from microflow.engine.distance import tree_wasserstein, tree_wasserstein_matrix
from microflow.engine.gromov import GromovAlignment, fgw_align
from microflow.engine.ingest import AlignedAbundance, AlignmentQC, align_to_tree
from microflow.engine.transport import TransportEngineError, transport_flow
from microflow.engine.tree import PhyloTree

__all__ = [
    "AlignedAbundance",
    "AlignmentQC",
    "BiomarkerResult",
    "GromovAlignment",
    "PhyloTree",
    "TransportEngineError",
    "align_to_tree",
    "benjamini_hochberg",
    "fgw_align",
    "permute_within_cohort",
    "topk_edge_jaccard",
    "transport_biomarkers",
    "transport_flow",
    "tree_wasserstein",
    "tree_wasserstein_matrix",
]
