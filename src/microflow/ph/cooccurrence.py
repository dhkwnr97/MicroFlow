r"""Spearman correlation -> distance matrix for the PH side-channel.

The Vietoris-Rips complex over a finite point cloud requires a distance
matrix. For microbiome co-occurrence we want two genera to be *close*
when they tend to rise and fall together across samples; classically
this is the Spearman rank correlation rho. We convert correlation to
distance via

    d_{ij} = 1 - |rho_{ij}|

so anti-correlated and co-correlated genera are both *close* (both are
informative co-fluctuations), and uncorrelated pairs are *far*.

The 1 - |rho| transform is a metric (it satisfies symmetry and the
triangle inequality on the unit interval); see Gower 1985.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

__all__ = [
    "cooccurrence_distance_matrix",
    "spearman_correlation_matrix",
]


def spearman_correlation_matrix(
    X: np.ndarray | pd.DataFrame,
    *,
    min_samples: int = 30,
) -> np.ndarray:
    r"""Compute the (features x features) Spearman rank correlation matrix.

    Implementation uses scipy's vectorized ``spearmanr`` on the
    samples-by-features matrix. NaN values in the output are replaced by
    zero - a NaN entry comes from a feature with zero variance across
    samples (constant column), which has no co-occurrence signal and is
    correctly modelled as 0 correlation.

    Args:
        X: (n_samples, n_features) numeric matrix or DataFrame.
        min_samples: Minimum number of samples to compute a stable
            correlation. Raises ValueError if fewer rows.

    Returns:
        (n_features, n_features) symmetric matrix with ones on the
        diagonal.
    """
    try:
        from scipy.stats import spearmanr
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.ph.cooccurrence requires scipy; install with the `[train]` extra."
        ) from exc

    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X must be 2D (n_samples, n_features); got shape {arr.shape}.")
    n_samples, n_features = arr.shape
    if n_samples < min_samples:
        raise ValueError(
            f"Need at least {min_samples} samples for a stable Spearman matrix; got {n_samples}."
        )
    if n_features < 2:
        return np.array([[1.0]], dtype=np.float64)

    rho, _ = spearmanr(arr, axis=0, nan_policy="omit")
    if np.ndim(rho) == 0:
        # scipy returns a scalar when n_features == 2; promote to 2x2.
        rho_scalar = float(rho)  # type: ignore[arg-type]
        return np.array([[1.0, rho_scalar], [rho_scalar, 1.0]], dtype=np.float64)
    rho_arr = np.asarray(rho, dtype=np.float64)
    rho_arr = np.where(np.isfinite(rho_arr), rho_arr, 0.0)
    # Enforce exact symmetry + unit diagonal (scipy can return slight asymmetry).
    rho_arr = 0.5 * (rho_arr + rho_arr.T)
    np.fill_diagonal(rho_arr, 1.0)
    return rho_arr


def cooccurrence_distance_matrix(
    X: np.ndarray | pd.DataFrame,
    *,
    min_samples: int = 30,
) -> np.ndarray:
    r"""Compute the (features x features) co-occurrence distance matrix.

    Returns ``d_{ij} = 1 - |rho_{ij}|`` on [0, 1]. The diagonal is
    exactly zero (a feature is at distance 0 from itself), and entries
    are clipped into ``[0, 1]`` to guard against floating-point spill.

    Args:
        X: (n_samples, n_features) numeric matrix.

    Returns:
        (n_features, n_features) symmetric matrix; non-negative; zero on
        the diagonal.
    """
    rho = spearman_correlation_matrix(X, min_samples=min_samples)
    dist = 1.0 - np.abs(rho)
    dist = np.clip(dist, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    # Re-enforce symmetry after clipping.
    dist = 0.5 * (dist + dist.T)
    return dist
