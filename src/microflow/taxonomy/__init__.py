"""Taxonomy: GTDB reference, placement, MetaPhlAn SGB and NCBI -> GTDB crosswalks (imported lazily)."""

from __future__ import annotations

import importlib

_EXPORTS = {
    "GTDBReference": "microflow.taxonomy.gtdb",
    "Placement": "microflow.taxonomy.placement",
    "place_lineages": "microflow.taxonomy.placement",
    "NCBICrosswalk": "microflow.taxonomy.ncbi_crosswalk",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'microflow.taxonomy' has no attribute {name!r}")
