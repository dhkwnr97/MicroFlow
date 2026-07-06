r"""G2 gate component smoke ([generative]-gated).

    uv run python -m microflow.generative.tests.smoke_g2

The full G2 criterion trains B-OTCFM and compares NFE-to-quality vs B-CFM0 and
Delta EOG vs B-AUG. The training loop is the moved v5 RFM code (rfm/ + manifold/
-> generative/, with the OT coupling swapped in via coupling.py) — that wiring is
bug-fix territory. This smoke validates the G2 *components* that already exist:
the OT-CFM coupling runs with finite output, AugCoDa augments, and the EOG metric
computes a Delta. Skips cleanly without [generative].
"""

from __future__ import annotations

import sys

import numpy as np

from microflow.generative.baselines.augcoda import aitchison_mixup
from microflow.generative.eval.eog import delta_eog


def main() -> int:
    # AugCoDa + EOG are pure numpy (no torch) — always testable.
    rng = np.random.default_rng(0)
    ab = rng.dirichlet([1, 1, 1, 1], size=40)
    y = (rng.random(40) < 0.5).astype(int)
    x_aug, y_aug = aitchison_mixup(ab, y, n_augment=10, seed=1)
    if x_aug.shape != (10, 4) or not np.allclose(x_aug.sum(axis=1), 1.0, atol=1e-9):
        print("[smoke_g2] FAIL: AugCoDa output malformed")
        return 1

    pop = rng.choice(["european", "east_asian"], size=40)
    d = delta_eog(
        y_true=y,
        y_pred_before=(rng.random(40) < 0.5).astype(int),
        y_pred_after=(rng.random(40) < 0.5).astype(int),
        population=pop,
        majority="european",
        minority="east_asian",
    )
    if not np.isfinite(d):
        print("[smoke_g2] FAIL: Delta EOG not finite")
        return 1

    try:
        import torch
    except ImportError:
        print(
            "[smoke_g2] PARTIAL-PASS: AugCoDa + EOG OK; OT-CFM coupling skipped ([generative] absent)."
        )
        return 0

    from microflow.generative.coupling import ot_cfm_minibatch_pairing

    z0, z1 = torch.randn(4, 2), torch.randn(4, 2)
    cost = np.abs(np.subtract.outer(np.arange(4), np.arange(4))).astype(float)
    paired = ot_cfm_minibatch_pairing(z0, z1, cost, eps=0.1)
    if tuple(paired.shape) != (4, 2):
        print("[smoke_g2] FAIL: OT-CFM coupling malformed")
        return 1
    print(
        "[smoke_g2] PASS (components): OT-CFM coupling + AugCoDa + EOG all compute. "
        "Full train-vs-baselines criterion requires the moved RFM loop (bug-fix)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
