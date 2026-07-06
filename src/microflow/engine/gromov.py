r"""Gromov-Wasserstein / Fused-GW cross-modality alignment (OPTIONAL extension).

Aligns 16S and shotgun community manifolds from their *internal* tree-Wasserstein
geometries, with **no paired samples** (Memoli 2011; Vayer 2020 FGW). This is the
natural generalization of the engine to two trees. Single-modality-first is core,
so this is fenced and run **only when its distortion diagnostic passes**; high
distortion => do not fuse, analyze modalities separately (R8).

Pure POT + numpy (``pot`` is a core dependency — the GW *path* is optional, not
the install). No torch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GromovAlignment:
    coupling: np.ndarray  # (n_x, n_y) soft cross-modality correspondence
    distortion: float  # FGW distance (structure mismatch); low => trustworthy
    fuse_recommended: bool  # distortion below the gate threshold?
    distortion_threshold: float


def fgw_align(
    d_16s: np.ndarray,
    d_shotgun: np.ndarray,
    feat_16s: np.ndarray,
    feat_shotgun: np.ndarray,
    *,
    beta: float = 0.5,
    eps: float = 0.05,
    distortion_threshold: float = 0.25,
) -> GromovAlignment:
    r"""Fused-Gromov-Wasserstein alignment of two modality manifolds.

    Args:
        d_16s, d_shotgun: intra-modality tree-Wasserstein distance matrices
            ``(n_x, n_x)``, ``(n_y, n_y)`` (unnormalized weighted UniFrac).
        feat_16s, feat_shotgun: shared-genus CLR/PhILR features for the FGW
            feature term (breaks the GW isometry ambiguity).
        beta: FGW structure-vs-feature trade-off (weights the GW/structure term).
        eps: entropic regularization.
        distortion_threshold: gate — fusion is recommended only below this.

    Returns:
        :class:`GromovAlignment`; consult ``fuse_recommended`` before using the
        coupling. High distortion => analyze modalities separately.
    """
    import ot

    feat_cost = ot.dist(
        np.asarray(feat_16s, dtype=np.float64), np.asarray(feat_shotgun, dtype=np.float64)
    )
    a = ot.unif(d_16s.shape[0])
    b = ot.unif(d_shotgun.shape[0])
    coupling, log = ot.gromov.entropic_fused_gromov_wasserstein(
        feat_cost,
        np.asarray(d_16s, dtype=np.float64),
        np.asarray(d_shotgun, dtype=np.float64),
        a,
        b,
        loss_fun="square_loss",
        alpha=beta,  # POT: alpha weights the GW (structure) term
        epsilon=eps,
        log=True,
    )
    distortion = float(log.get("fgw_dist", np.inf))
    return GromovAlignment(
        coupling=np.asarray(coupling, dtype=np.float64),
        distortion=distortion,
        fuse_recommended=distortion < distortion_threshold,
        distortion_threshold=distortion_threshold,
    )
