r"""Persistent homology side-channel for the RFM conditioning.

FINAL_03 section 3 / paper2_latentflow/CLAUDE.md prescribe a topological
signature of the per-cohort species co-occurrence matrix as an auxiliary
input to the conditioning encoder. The pipeline is:

    abundance (samples x features) per cohort
        -> Spearman correlation across samples per (feature, feature)
        -> distance matrix  d_{ij} = 1 - |rho_{ij}|
        -> Vietoris-Rips persistence (giotto-tda)
        -> H0 + H1 persistence diagram (birth, death) pairs
        -> 20 x 20 persistence image (Gaussian smear)
        -> 400-dim feature vector concatenated into conditioning slot

The vector is *cohort-level*, not sample-level: all samples in cohort C
share the same PH features. This is intentional - the topological
signature is a property of the cohort's co-occurrence network, not of
any individual sample.

Submodules:
    cooccurrence: Spearman -> distance helpers.
    persistence:  Vietoris-Rips + persistence-image transform.

Both submodules import ``giotto-tda`` lazily so that ``import microflow``
on a minimal install does not require the heavy topology stack.
"""

from __future__ import annotations

from microflow.ph.cooccurrence import (
    cooccurrence_distance_matrix,
    spearman_correlation_matrix,
)
from microflow.ph.persistence import (
    PERSISTENCE_IMAGE_BINS,
    persistence_image_vector,
    vietoris_rips_diagram,
)

__all__ = [
    "PERSISTENCE_IMAGE_BINS",
    "cooccurrence_distance_matrix",
    "persistence_image_vector",
    "spearman_correlation_matrix",
    "vietoris_rips_diagram",
]
