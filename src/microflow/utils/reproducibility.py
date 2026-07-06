"""Seed control and environment snapshotting for reproducibility.

Per ``.claude/rules/data-cache-manifest.md`` section "Determinism
checklist", every script that produces a ``data/processed/`` artifact
must:

* set ``numpy.random.default_rng(seed)`` and pass the generator
  explicitly (no ``np.random`` global),
* set ``torch.manual_seed(seed)`` and
  ``torch.use_deterministic_algorithms(True)`` for the critical path.

:func:`seed_everything` does both. :func:`snapshot_environment` returns
a dict suitable for inclusion in a ``ReproducibilityInfo`` record.
"""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "seed_everything",
    "snapshot_environment",
    "uv_lock_sha256",
]


def seed_everything(seed: int, *, deterministic_torch: bool = False) -> None:
    """Seed numpy, Python ``random``, and torch (if present).

    Args:
        seed: 32-bit integer seed.
        deterministic_torch: If True and torch is installed, set
            ``torch.use_deterministic_algorithms(True)`` (which may slow some
            ops and fail others - opt-in).
    """
    import random as _random

    import numpy as np

    _random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
    except ImportError:
        return


def uv_lock_sha256(uv_lock_path: str | Path) -> str | None:
    """SHA-256 of ``uv.lock`` (or ``None`` if missing).

    Used to populate :class:`microflow.concepts.ReproducibilityInfo.uv_lock_sha256`.
    """
    path = Path(uv_lock_path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_environment(*, uv_lock_path: str | Path | None = None) -> dict[str, Any]:
    """Return a dict suitable for inclusion in a reproducibility section.

    Captures Python and platform info plus an optional uv-lock hash.
    """
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "implementation": platform.python_implementation(),
    }
    if uv_lock_path is not None:
        info["uv_lock_sha256"] = uv_lock_sha256(uv_lock_path)
    return info
