r"""G0 gate smoke — "the engine computes" (month-2 criterion).

Invoked by the ``gate-check`` skill:

    uv run python -m microflow.engine.tests.smoke_g0

Asserts, on synthetic data (no external downloads):
  1. the two engine invariants (decomposition vs hand value; conservation ~0);
  2. the DEBIAS-M **leakage safeguard** — bias factors fit on training cohorts
     only exclude the held-out cohort;
  3. **reproducibility** — the ranked biomarker output is byte-identical across
     two re-runs with the same seed (the artifact_sha256 stability criterion).

Exits 0 on success, non-zero on any failure.
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from microflow.engine.biomarkers import transport_biomarkers
from microflow.engine.transport import transport_flow
from microflow.engine.tree import PhyloTree
from microflow.preprocessing.debias_m import apply_debias_m, fit_debias_m

_TOY_NEWICK = "((A:1,B:1)X:1,(C:1,D:1)Y:1)root;"


def _planted() -> tuple[np.ndarray, np.ndarray, np.ndarray, PhyloTree]:
    tree = PhyloTree.from_newick(_TOY_NEWICK, tree_identity="toy")
    rng = np.random.default_rng(0)
    rows, case, cohort = [], [], []
    for ch in ("c1", "c2"):
        for _ in range(15):
            rows.append(rng.dirichlet([8, 8, 2, 2]))
            case.append(True)
            cohort.append(ch)
        for _ in range(15):
            rows.append(rng.dirichlet([2, 2, 8, 8]))
            case.append(False)
            cohort.append(ch)
    return np.array(rows), np.array(case), np.array(cohort), tree


def main() -> int:
    # 1. Invariants.
    tree = PhyloTree.from_newick(_TOY_NEWICK, tree_identity="toy")
    plan = transport_flow(np.array([0.5, 0.5, 0.0, 0.0]), np.array([0.0, 0.0, 0.5, 0.5]), tree)
    if abs(plan.total_w1 - 4.0) > 1e-9:
        print(f"[smoke_g0] FAIL: decomposition W1={plan.total_w1} != 4.0")
        return 1
    if plan.conservation_residual > 1e-12:
        print(f"[smoke_g0] FAIL: conservation residual {plan.conservation_residual:.3e}")
        return 1

    # 2. DEBIAS-M leakage safeguard: fit on c1 only; held-out c2 must be excluded.
    abundance, case_mask, cohorts, tree = _planted()
    model = fit_debias_m(abundance, cohorts, training_cohorts=("c1",), feature_ids=tree.leaf_ids)
    if not model.excludes("c2"):
        print("[smoke_g0] FAIL: held-out cohort 'c2' leaked into debiasm_training_cohorts")
        return 1
    corrected = apply_debias_m(model, abundance, cohorts)
    if not np.allclose(corrected.sum(axis=1), 1.0, atol=1e-9):
        print("[smoke_g0] FAIL: DEBIAS-M output is not a closed composition")
        return 1

    # 3. Reproducibility: identical ranked output across two seeded re-runs.
    res1 = transport_biomarkers(corrected, case_mask, cohorts, tree, n_perm=199, seed=7)
    res2 = transport_biomarkers(corrected, case_mask, cohorts, tree, n_perm=199, seed=7)
    h1 = hashlib.sha256(res1.to_frame().to_csv(index=False).encode()).hexdigest()
    h2 = hashlib.sha256(res2.to_frame().to_csv(index=False).encode()).hexdigest()
    if h1 != h2:
        print("[smoke_g0] FAIL: biomarker output not reproducible across re-runs")
        return 1

    print(
        f"[smoke_g0] PASS: invariants OK, leakage-safe (train=c1, held-out=c2), reproducible (sha={h1[:12]})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
