"""OPTIONAL, G2-gated Flow-Matching extension — NOT the core contribution.

This subpackage is the only place the deep-learning stack
(``torch`` / ``geoopt`` / ``ott-jax`` / ``jax`` / ``numpyro``) may be imported,
and only under the ``[generative]`` extra. The closed-form transport-plan
engine (``microflow.engine``) ships regardless and never imports from here.

The generator is phylogenetic Conditional Flow Matching whose minibatch
source->target coupling is the tree-Wasserstein OT plan (OT-CFM; Tong 2024).
It is justified **only** on few-step efficiency (vs plain-coupling CFM) and
fairness (equal-opportunity-gap reduction vs AugCoDa) — **never on prediction
accuracy** (Finding 1). If training is unstable or it beats neither baseline,
the paper ships unchanged as the closed-form-engine paper and this becomes
future work (GENOT named as the next implementation).

Submodules (migrated from the v5 ``rfm`` / ``manifold`` / ``alignment`` trees;
guard every torch import with a clear "install the [generative] extra" message):
    rfm:       OT-CFM model / loss / training / sampler.
    manifold:  Poincaré-ball primitives (tree-anchored latent geometry).
    baselines: plain-coupling CFM (B-CFM0) and AugCoDa (B-AUG).
    eval:      EOG / NFE-to-quality / conditioning-collapse diagnostics.
"""

from __future__ import annotations
