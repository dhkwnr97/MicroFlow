r"""The OT-CFM minibatch coupling — the single v6 change vs vanilla CFM.

OPTIONAL / G2-gated. Vanilla Conditional Flow Matching pairs source and target
samples *randomly*; OT-CFM (Tong et al. TMLR 2024) pairs them by the optimal-
transport plan, yielding straighter, lower-cost trajectories (fewer NFE to a
target sample quality). v6's specialization: the OT cost is the **tree-Wasserstein
(= weighted-UniFrac) cost**, so the flow learns evolutionary-transport-optimal
displacement — phylogeny-intrinsic by construction.

``B-CFM0`` (the plain-CFM ablation, ``v6_03 §8``) is exactly this with random
pairing (``z1_paired = z1``), isolating what the OT coupling buys.

POT (``ot``) is a core dependency, but ``torch`` is the [generative] extra and is
imported lazily/guarded — this module lives behind the fence.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def ot_cfm_minibatch_pairing(
    z0: Any,
    z1: Any,
    cost_matrix: np.ndarray,
    *,
    eps: float = 0.05,
    seed: int = 20260514,
) -> Any:
    r"""Reorder target latents ``z1`` per the entropic OT plan (the OT-CFM coupling).

    Args:
        z0: ``(B, d)`` source latents (wrapped-normal base on the ball). torch tensor.
        z1: ``(B, d)`` target (data) latents. torch tensor.
        cost_matrix: ``(B, B)`` tree-Wasserstein cost between source ``i`` and
            target ``j`` (computed in the edge-mass / tangent representation).
        eps: entropic regularization for the Sinkhorn OT plan.
        seed: RNG seed for the stochastic per-source target draw.

    Returns:
        ``z1`` reordered so row ``i`` is an OT-coupled target for source ``i``.
        For the plain-CFM ablation (``B-CFM0``) skip this call and use ``z1`` as is.
    """
    import ot  # POT (core dep)
    import torch  # the [generative] extra

    b0, b1 = cost_matrix.shape
    a = ot.unif(b0)
    b = ot.unif(b1)
    plan = ot.sinkhorn(a, b, np.asarray(cost_matrix, dtype=np.float64), reg=eps)  # (B0, B1)
    # Sample one target per source from the (row-normalized) plan.
    row_sums = plan.sum(axis=1, keepdims=True)
    probs = torch.as_tensor(plan / np.clip(row_sums, 1e-12, None), dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    j = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)
    return z1[j]
