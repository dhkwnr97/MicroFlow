r"""The "microbiome-GPS" map: UMAP on the precomputed UniFrac distance matrix.

Embeds the tree-Wasserstein (= weighted-UniFrac, alpha=1, unnormalized) distance
matrix among reference samples into 2-3D, onto which a query sample can be
located relative to global reference populations (mGPS 2024; Armstrong 2021).

Exploratory only: reports a trustworthiness score, expects ~200-taxon feature
selection upstream, and is **not** a classifier. UMAP-on-UniFrac only — no
hyperbolic-embedding route (removed at review).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from microflow.concepts.transport import PopulationCoordinate, TreeOTDistance


@dataclass(frozen=True)
class MicrobiomeMap:
    """A fitted reference map + per-sample coordinates."""

    embedding: np.ndarray  # (n, n_components)
    coordinates: tuple[PopulationCoordinate, ...]
    trustworthiness: float
    reducer: object  # fitted umap.UMAP (for out-of-sample transform)
    out_of_map_threshold: float


def population_map(
    distance: TreeOTDistance,
    *,
    population_labels: dict[str, str] | None = None,
    n_neighbors: int = 80,
    min_dist: float = 1.0,
    n_components: int = 2,
    seed: int = 20260514,
    out_of_map_quantile: float = 0.95,
) -> MicrobiomeMap:
    r"""Fit a UMAP map on a precomputed tree-Wasserstein distance matrix.

    Args:
        distance: a :class:`TreeOTDistance` (unnormalized weighted UniFrac).
        population_labels: optional ``sample_id -> population`` map; the nearest
            reference population is attached to each coordinate.
        n_neighbors, min_dist: UMAP params tuned to preserve global geometry.
        out_of_map_quantile: a query farther than this quantile of reference
            nearest-neighbour distances is flagged ``out_of_map``.
    """
    import umap
    from sklearn.manifold import trustworthiness

    d = distance.distances
    sample_ids = distance.sample_ids
    reducer = umap.UMAP(
        metric="precomputed",
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=n_components,
        random_state=seed,
    )
    embedding = np.asarray(reducer.fit_transform(d), dtype=np.float64)

    # Reference nearest-neighbour distances (ignore the zero diagonal) -> OOM threshold.
    masked = d + np.eye(len(d)) * d.max()
    nn_dist = masked.min(axis=1)
    oom_threshold = float(np.quantile(nn_dist, out_of_map_quantile))

    tw = float(
        trustworthiness(
            d, embedding, n_neighbors=min(n_neighbors, len(d) - 1), metric="precomputed"
        )
    )

    coords: list[PopulationCoordinate] = []
    for i, sid in enumerate(sample_ids):
        nearest_pop = None
        if population_labels is not None:
            j = int(np.argmin(masked[i]))
            nearest_pop = population_labels.get(sample_ids[j])
        coords.append(
            PopulationCoordinate(
                sample_id=sid,
                coordinates=tuple(float(x) for x in embedding[i]),
                nearest_reference_population=nearest_pop,
                out_of_map=bool(nn_dist[i] > oom_threshold),
            )
        )
    return MicrobiomeMap(
        embedding=embedding,
        coordinates=tuple(coords),
        trustworthiness=tw,
        reducer=reducer,
        out_of_map_threshold=oom_threshold,
    )
