"""Runnable engine smokes (invoked as ``python -m microflow.engine.tests.<name>``).

These are deliberately importable/runnable modules (not only pytest files) so
the ``verify-pipeline`` and ``gate-check`` skills can call them directly:

    smoke_transport: asserts the two engine invariants on a toy tree.
    smoke_g0:        invariants + DEBIAS-M leakage check + SHA reproducibility.
"""

from __future__ import annotations
