r"""Smoke tests for the PH (persistent-homology) side-channel.

These tests only exercise the math pipeline (Spearman -> distance ->
Vietoris-Rips -> persistence image). They do NOT verify that the resulting
features improve downstream predictions - that's the ablation-row job.

The test is skipped if scipy or giotto-tda are unavailable (lightweight
install path).
"""

from __future__ import annotations

import numpy as np
import pytest


def _have(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


@pytest.mark.skipif(not _have("scipy"), reason="scipy not installed")
def test_distance_matrix_is_valid_metric() -> None:
    """1 - |rho| is non-negative, symmetric, with zero diagonal."""
    from microflow.ph.cooccurrence import cooccurrence_distance_matrix

    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 5))  # 60 samples, 5 features
    D = cooccurrence_distance_matrix(X, min_samples=30)
    assert D.shape == (5, 5)
    assert np.allclose(np.diag(D), 0.0)
    assert np.allclose(D, D.T, atol=1e-12)
    assert (D >= 0.0).all() and (D <= 1.0).all()


@pytest.mark.skipif(
    not (_have("scipy") and _have("gtda")),
    reason="scipy/giotto-tda not installed",
)
def test_persistence_image_vector_shape() -> None:
    """PH vector length = n_dims * n_bins * n_bins."""
    from microflow.ph.cooccurrence import cooccurrence_distance_matrix
    from microflow.ph.persistence import (
        PERSISTENCE_IMAGE_BINS,
        persistence_image_vector,
        vietoris_rips_diagram,
    )

    rng = np.random.default_rng(0)
    # 40 samples, 8 genera; injects a soft cluster structure so H1 is non-empty.
    base = rng.normal(size=(40, 4))
    X = np.concatenate([base, base + rng.normal(scale=0.1, size=base.shape)], axis=1)
    D = cooccurrence_distance_matrix(X, min_samples=30)
    diag = vietoris_rips_diagram(D, homology_dims=(0, 1))
    vec = persistence_image_vector(diag, n_bins=PERSISTENCE_IMAGE_BINS, homology_dims=(0, 1))
    expected = 2 * PERSISTENCE_IMAGE_BINS * PERSISTENCE_IMAGE_BINS
    assert vec.shape == (expected,)
    assert np.isfinite(vec).all()
    assert vec.sum() > 0.0  # not the trivial all-zero image
