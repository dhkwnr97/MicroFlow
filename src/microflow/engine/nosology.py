r"""Geometry between flows (PRD section 4.3, B6).

Delta_{dd'} = ||f^(d) - f^(d')||_KR = W1(p^d + q^d', p^d' + q^d), a W1 distance
between equal-mass measures.  KR is an l1 norm, so (V, Delta) embeds isometrically
in l1 and is therefore of negative type: sqrt(Delta) is Euclidean-embeddable.
Classical MDS on sqrt(Delta) (i.e. double-centring -Delta/2) has no negative
eigenvalues up to round-off; we report the smallest eigenvalue as a check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from microflow.engine.space import TransportSpace


def flow_distances(space: TransportSpace, F: np.ndarray) -> np.ndarray:
    F = np.atleast_2d(np.asarray(F, dtype=float))
    D = F.shape[0]
    out = np.zeros((D, D))
    for i in range(D):
        out[i] = space.kr_norm(F - F[i][None, :])
    return (out + out.T) / 2.0


@dataclass
class PCoA:
    coords: np.ndarray  # (D, k)
    eigenvalues: np.ndarray  # all eigenvalues (descending)
    explained: np.ndarray  # share of positive eigenvalue mass per axis
    min_eigenvalue: float


def sqrt_pcoa(delta: np.ndarray, k: int = 2) -> PCoA:
    """Classical MDS of the metric sqrt(delta): squared distances = delta."""
    delta = np.asarray(delta, dtype=float)
    n = delta.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ delta @ J
    vals, vecs = np.linalg.eigh(B)
    o = np.argsort(vals)[::-1]
    vals, vecs = vals[o], vecs[:, o]
    pos = np.clip(vals, 0, None)
    coords = vecs[:, :k] * np.sqrt(pos[:k])
    expl = pos / pos.sum() if pos.sum() > 0 else pos
    return PCoA(coords, vals, expl[:k], float(vals.min()))
