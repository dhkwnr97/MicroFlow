"""Reproducibility-manifest tooling (content-hashed provenance records).

Every artifact carries a ``manifest.toml`` recording the inputs and parameters
needed to reproduce it. **Never hand-edit a manifest** — only this subpackage
writes them (project prohibition).

v6 manifest fields (v6_05 §9): ``tree_identity`` per modality (Greengenes2
version / GTDB release), ``debiasm_training_cohorts`` (the leakage safeguard —
must exclude the artifact's own held-out cohort), ``unifrac_alpha=1``,
``normalized=false`` (the engine uses *unnormalized* weighted UniFrac so the
W1 decomposition holds), ``autogluon_preset``, ``conformal_method``,
``gw_distortion`` (when cross-modality fusion is used), seeds, and
``artifact_sha256``.

Modules:
    write:      build + write a manifest for an artifact.
    verify_all: confirm every recorded artifact_sha256 matches disk AND no
                processed artifact's debiasm_training_cohorts includes its own
                held-out cohort (the CI leakage check).
"""

from __future__ import annotations

from microflow.manifest.verify_all import verify_all, verify_manifest
from microflow.manifest.write import sha256_file, write_manifest

__all__ = ["sha256_file", "verify_all", "verify_manifest", "write_manifest"]
