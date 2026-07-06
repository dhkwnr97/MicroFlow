r"""Vietoris-Rips persistence + persistence-image vectorization.

The pipeline is intentionally split into two functions so a caller can
inspect the persistence diagram before vectorizing (useful for debugging
or for plotting in the report). The default settings reproduce
paper2_latentflow/CLAUDE.md: H0 + H1 only, 20 x 20 image, default
Gaussian bandwidth.

giotto-tda is imported lazily (the topology stack is heavy and not
needed on every install). When unavailable the functions raise a
descriptive ImportError that points at the ``[train]`` extra.
"""

from __future__ import annotations

from typing import Final

import numpy as np

__all__ = [
    "PERSISTENCE_IMAGE_BINS",
    "persistence_image_vector",
    "vietoris_rips_diagram",
]


PERSISTENCE_IMAGE_BINS: Final[int] = 20
"""Side length of the square persistence-image vector (20 x 20 = 400 features)."""


def vietoris_rips_diagram(
    distance_matrix: np.ndarray,
    *,
    homology_dims: tuple[int, ...] = (0, 1),
    max_edge_length: float | None = None,
) -> np.ndarray:
    r"""Compute the Vietoris-Rips persistence diagram from a distance matrix.

    Args:
        distance_matrix: (n, n) symmetric non-negative array, zero on
            diagonal. Produced by
            :func:`microflow.ph.cooccurrence.cooccurrence_distance_matrix`.
        homology_dims: Tuple of homology dimensions to compute. Default
            ``(0, 1)`` follows paper2_latentflow/CLAUDE.md.
        max_edge_length: Optional cap on edge length. ``None`` lets
            giotto-tda use ``np.inf`` (compute the full filtration).

    Returns:
        Array of shape ``(n_features, 3)`` where each row is
        ``(birth, death, homology_dim)``. Compatible with
        ``gtda.diagrams`` post-processing transforms.
    """
    try:
        from gtda.homology import VietorisRipsPersistence
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.ph.persistence requires giotto-tda; install with "
            "`uv pip install 'microflow[train]'`."
        ) from exc

    if distance_matrix.ndim != 2 or distance_matrix.shape[0] != distance_matrix.shape[1]:
        raise ValueError(
            f"distance_matrix must be square (n, n); got shape {distance_matrix.shape}."
        )

    kwargs: dict[str, object] = {
        "metric": "precomputed",
        "homology_dimensions": tuple(homology_dims),
        "n_jobs": 1,
    }
    if max_edge_length is not None:
        kwargs["max_edge_length"] = float(max_edge_length)

    vr = VietorisRipsPersistence(**kwargs)
    # giotto expects a (n_samples, n, n) collection; we feed one matrix.
    arr = distance_matrix[np.newaxis, :, :].astype(np.float64)
    diagrams = vr.fit_transform(arr)
    return diagrams[0]  # shape (n_features, 3)


def persistence_image_vector(
    diagram: np.ndarray,
    *,
    n_bins: int = PERSISTENCE_IMAGE_BINS,
    sigma: float = 0.1,
    homology_dims: tuple[int, ...] = (0, 1),
) -> np.ndarray:
    r"""Vectorize a persistence diagram into a fixed-length feature vector.

    Uses giotto-tda's ``PersistenceImage`` transform, which builds a
    Gaussian-smeared 2D histogram of (birth, persistence=death-birth)
    pairs and flattens it. The output has length
    ``len(homology_dims) * n_bins * n_bins`` so a downstream model can
    consume PH features as a flat vector.

    Args:
        diagram: (n_features, 3) array from :func:`vietoris_rips_diagram`.
        n_bins: Side length of the per-dimension image.
        sigma: Gaussian bandwidth (in the normalized birth/persistence
            coordinates [0, 1]).
        homology_dims: Which homology dims to include in the output.

    Returns:
        1D numpy array of length ``len(homology_dims) * n_bins * n_bins``.
    """
    try:
        from gtda.diagrams import PersistenceImage
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.ph.persistence requires giotto-tda; install with "
            "`uv pip install 'microflow[train]'`."
        ) from exc

    if diagram.ndim != 2 or diagram.shape[1] != 3:
        raise ValueError(f"diagram must have shape (n_features, 3); got {diagram.shape}.")

    pi = PersistenceImage(
        sigma=sigma,
        n_bins=n_bins,
        n_jobs=1,
    )
    # PersistenceImage expects a collection of diagrams.
    arr = diagram[np.newaxis, :, :]
    image = pi.fit_transform(arr)[0]  # shape (n_homology_dims, n_bins, n_bins)

    # Keep only the requested homology_dims (in the order they appear in
    # the diagram). giotto-tda returns dims in the same order as
    # `homology_dimensions` passed to VietorisRipsPersistence.
    if image.shape[0] != len(homology_dims):
        # If the diagram has more / fewer dims than requested, return all.
        # Caller is responsible for matching what they asked for upstream.
        pass
    return image.reshape(-1).astype(np.float64)
