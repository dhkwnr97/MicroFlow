r"""OT-CFM coupling micro-smoke (verify-pipeline step 7; [generative]-gated).

    uv run python -m microflow.generative.tests.smoke_otcfm

Skips cleanly (exit 0) when torch is absent — the closed-form core must verify
green without the deep-learning stack. When [generative] is installed, exercises
``ot_cfm_minibatch_pairing`` on tiny tensors and asserts a finite, correctly-
shaped OT-coupled target batch.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    try:
        import torch
    except ImportError:
        print(
            "[smoke_otcfm] SKIP: [generative] extra not installed (torch absent) — core is fine without it."
        )
        return 0

    from microflow.generative.coupling import ot_cfm_minibatch_pairing

    b, d = 4, 2
    z0 = torch.randn(b, d)
    z1 = torch.randn(b, d)
    # Toy tree-Wasserstein-style cost: distinct rows so the OT plan is non-trivial.
    cost = np.abs(np.subtract.outer(np.arange(b), np.arange(b))).astype(float)
    paired = ot_cfm_minibatch_pairing(z0, z1, cost, eps=0.1, seed=0)
    if tuple(paired.shape) != (b, d) or not torch.isfinite(paired).all():
        print("[smoke_otcfm] FAIL: OT-coupled targets malformed")
        return 1
    print("[smoke_otcfm] PASS: OT-CFM coupling produces a finite (B, d) target batch.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
