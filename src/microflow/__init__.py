"""MicroFlow: an agent-callable microbiome toolkit.

The shipped, named contribution is the **closed-form phylogenetic transport-plan
engine** (tree-Wasserstein = weighted UniFrac, alpha=1, unnormalized; per-edge
flow ``f_e = p_e - q_e``; no training). Flow Matching is an optional, G2-gated
extension justified only on few-step efficiency + fairness, never accuracy.

The top-level package is intentionally thin. Functionality lives in submodules:

Core (CPU, closed-form — the science that ships):
    - microflow.engine:        tree-Wasserstein distance + transport flow f_e
                               (THE contribution) + biomarker permutation test.
    - microflow.features:      PhILR balances (the single feature coordinate).
    - microflow.map:           UMAP-on-UniFrac "microbiome-GPS" map (minor).
    - microflow.concepts:      Pydantic concept ontology (the typed boundary).
    - microflow.io:            User-data ingestion and validation.
    - microflow.preprocessing: abundance -> tree-aligned + DEBIAS-M (leakage-safe).
    - microflow.downstream:    AutoGluon classifier + cohort-conditional conformal + SHAP.
    - microflow.manifest:      content-hashed reproducibility records.
    - microflow.analyst:       multi-provider LLM-as-Analyst (interprets, never predicts).
    - microflow.reporting:     PDF/HTML report generation.
    - microflow.mcp_servers:   FastMCP delivery layer (microflow serve).

Optional extension (fenced behind the ``[generative]`` extra; never imported by
the engine path):
    - microflow.generative:    phylogenetic OT-CFM (rfm / manifold / alignment).

Deprecated v5 side-channels (quarantined, excluded from the public API):
    - microflow._deprecated_v5: persistent homology, MGM foundation-model embedding.
"""

from __future__ import annotations

from microflow.version import __version__

__all__ = ["__version__"]
