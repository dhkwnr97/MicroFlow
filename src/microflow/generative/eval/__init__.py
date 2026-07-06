"""Fairness-first evaluation for the optional OT-CFM generator (G2).

    eog: per-population equal-opportunity gap |TPR_maj - TPR_min| before/after
         augmentation (the success metric — NOT AUPRC).
    (NFE-to-quality and conditioning-collapse diagnostics live with the training
     loop in the moved v5 rfm/ code.)

Pr(Delta EOG < 0) is read off the hierarchical-Bayes effect model
(microflow.downstream.bayes_effect, numpyro — the [generative] extra).
"""

from __future__ import annotations
