r"""AugCoDa — Aitchison-geometry compositional augmentation (the must-beat baseline).

AugCoDa (Gordon-Rodriguez, Quinn, Cunningham 2022) augments compositional data
in Aitchison geometry; it is dead simple and sets strong baselines on several
disease tasks. It is the **mandatory** comparator for the optional OT-CFM
generator: the flow is justified only if it beats AugCoDa on the *fairness /
coverage* metric (per-population EOG), NOT on AUPRC (where AugCoDa is strong and
any gain is within fold SD; ``v6_03 §6.3``).

This implements Aitchison mixup: a new sample is the Aitchison interpolation of
two same-class compositions x1, x2 with weight lambda ~ Beta,

    closure(x1^lambda  (.)  x2^(1-lambda)) = softmax(lambda*log x1 + (1-lambda)*log x2),

which is a geodesic on the simplex under the Aitchison metric. Pure numpy — no
torch — though it lives under the [generative] fence as a generator comparator.
"""

from __future__ import annotations

import numpy as np


def aitchison_mixup(
    abundance: np.ndarray,
    labels: np.ndarray,
    *,
    n_augment: int,
    alpha: float = 2.0,
    pseudocount: float = 1e-6,
    seed: int = 20260514,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate ``n_augment`` within-class Aitchison-mixup samples.

    Args:
        abundance: ``(n, m)`` relative abundances (rows sum to ~1).
        labels: ``(n,)`` integer class labels.
        n_augment: number of synthetic samples to generate.
        alpha: Beta(alpha, alpha) parameter for the mixing weight.
        pseudocount: floor before the log.
        seed: RNG seed.

    Returns:
        ``(X_aug, y_aug)`` — synthetic compositions (rows sum to 1) and their labels.
    """
    rng = np.random.default_rng(seed)
    log_ab = np.log(np.asarray(abundance, dtype=np.float64) + pseudocount)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    by_class = {c: np.flatnonzero(labels == c) for c in classes}

    X_aug = np.empty((n_augment, abundance.shape[1]), dtype=np.float64)
    y_aug = np.empty(n_augment, dtype=labels.dtype)
    for k in range(n_augment):
        c = classes[rng.integers(len(classes))]
        idx = by_class[c]
        i, j = idx[rng.integers(len(idx))], idx[rng.integers(len(idx))]
        lam = float(rng.beta(alpha, alpha))
        mixed_log = lam * log_ab[i] + (1.0 - lam) * log_ab[j]
        mixed = np.exp(mixed_log - mixed_log.max())  # stabilized softmax
        X_aug[k] = mixed / mixed.sum()
        y_aug[k] = c
    return X_aug, y_aug
