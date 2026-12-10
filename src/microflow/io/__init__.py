"""Input / output: profile readers, file inspection, validation and bundles.

Names are imported lazily so that ``import microflow.io.profiles`` stays light.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "ProfileSet": "microflow.io.profiles",
    "read_any": "microflow.io.readers",
    "read_metadata": "microflow.io.readers",
    "ProfileReadError": "microflow.io.readers",
    "inspect_file": "microflow.io.detect",
    "validate": "microflow.io.validate",
    "Issue": "microflow.io.validate",
    "write_bundle": "microflow.io.bundle",
    "read_bundle": "microflow.io.bundle",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'microflow.io' has no attribute {name!r}")
