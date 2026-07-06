"""Alias module: ``microflow.map.population`` -> the UMAP-on-UniFrac map.

The canonical implementation lives in :mod:`microflow.map.gps`; this thin
re-export provides the intuitive ``microflow.map.population`` import path.
"""

from __future__ import annotations

from microflow.map.gps import MicrobiomeMap, population_map

__all__ = ["MicrobiomeMap", "population_map"]
