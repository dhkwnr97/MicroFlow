"""The "microbiome-GPS" map (minor exploratory output).

A UMAP embedding of the precomputed weighted-UniFrac (tree-Wasserstein, alpha=1)
distance matrix among reference samples, onto which a query sample can be
located relative to global reference populations (precedent: mGPS 2024;
Armstrong 2021 q2-umap). It falls out of the engine's distance matrix at no
extra method cost.

Post-review scope: **UMAP-on-UniFrac only** — the second, hyperbolic-embedding
route was removed as polish (the tree<->hyperbolic correspondence is relevant
only to the optional generator's latent geometry, not to this map).

Honest caveats (mGPS 2024): the whole microbiome overlaps too much across
regions for biogeography, so the map uses feature selection (~200 informative
taxa), reports a trustworthiness/continuity score, flags PCoA horseshoe
artifacts, and is treated as **exploratory, not a classifier**.

Modules:
    gps:        UMAP(metric="precomputed") -> PopulationCoordinate + out-of-map flag.
    population: alias re-export of ``gps`` (the intuitive ``microflow.map.population``).
"""

from __future__ import annotations

from microflow.map.gps import MicrobiomeMap, population_map

__all__ = ["MicrobiomeMap", "population_map"]
