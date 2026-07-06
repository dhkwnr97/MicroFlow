r"""Ordination + PERMANOVA on the tree-Wasserstein (= weighted-UniFrac) distance.

This replaces the exploratory UMAP "GPS map" with the reviewer-relevant question:
**how much community variance is explained by Disease vs by cohort/geography?**

- PCoA (principal coordinate analysis) is the principled linear ordination for a
  *distance matrix* (PCA is for a feature matrix; do not PCA a distance). t-SNE/
  UMAP cluster structure is hyperparameter-dependent and a methods reviewer
  distrusts it — so we quantify with PERMANOVA rather than eyeballing clusters.
- PERMANOVA (Anderson 2001) tests whether groups differ in multivariate space and
  yields an effect size R² = SS_among / SS_total. scikit-bio reports the pseudo-F
  and p-value; we recover R² exactly from the F-ratio:
  R² = (g-1)·F / ((g-1)·F + (N-g)),  with g groups and N samples.

All functions take the raw ``(n, n)`` distance array + sample ids (e.g.
``TreeOTDistance.distances`` / ``.sample_ids``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PermanovaResult:
    """One PERMANOVA factor: effect size (R²), pseudo-F, p, and design counts."""

    factor: str
    r2: float
    pseudo_f: float
    p_value: float
    n: int
    groups: int
    permutations: int

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "factor": self.factor,
            "r2": self.r2,
            "pseudo_f": self.pseudo_f,
            "p_value": self.p_value,
            "n": self.n,
            "groups": self.groups,
            "permutations": self.permutations,
        }


def _clean_square(distances: np.ndarray) -> np.ndarray:
    """Return a symmetric, hollow float64 copy (skbio DistanceMatrix is strict)."""
    d = np.asarray(distances, dtype=np.float64).copy()
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    return d


def permanova_report(
    distances: np.ndarray,
    sample_ids: list[str] | tuple[str, ...],
    grouping: list[str],
    *,
    factor: str = "factor",
    permutations: int = 999,
) -> PermanovaResult:
    r"""Run PERMANOVA for one categorical factor; return effect size R² + p.

    R² is computed from scikit-bio's pseudo-F: ``R² = df_a·F / (df_a·F + df_w)``
    with ``df_a = groups - 1`` and ``df_w = N - groups``.
    """
    import pandas as pd
    from skbio.stats.distance import DistanceMatrix, permanova

    ids = [str(s) for s in sample_ids]
    dm = DistanceMatrix(_clean_square(distances), ids=ids)
    g = pd.Series([str(x) for x in grouping], index=ids, name=factor)
    res = permanova(dm, g, permutations=permutations)
    f_stat = float(res["test statistic"])
    n = int(res["sample size"])
    k = int(res["number of groups"])
    df_a, df_w = k - 1, n - k
    denom = df_a * f_stat + df_w
    r2 = (df_a * f_stat) / denom if denom > 0 else float("nan")
    return PermanovaResult(factor, r2, f_stat, float(res["p-value"]), n, k, permutations)


def pcoa_coords(
    distances: np.ndarray,
    sample_ids: list[str] | tuple[str, ...],
    *,
    n_axes: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """PCoA on the distance matrix; return ``(coords (n, n_axes), proportion_explained (n_axes,))``."""
    from skbio.stats.distance import DistanceMatrix
    from skbio.stats.ordination import pcoa

    dm = DistanceMatrix(_clean_square(distances), ids=[str(s) for s in sample_ids])
    res = pcoa(dm)  # keep default decomposition; slice top axes below
    coords = np.asarray(res.samples.iloc[:, :n_axes].to_numpy(), dtype=np.float64)
    prop = np.asarray(res.proportion_explained, dtype=np.float64)[:n_axes]
    return coords, prop


def pcoa_panels(
    distances: np.ndarray,
    sample_ids: list[str] | tuple[str, ...],
    color_groups: dict[str, list[str]],
    out_path: str,
    *,
    title: str = "PCoA on tree-Wasserstein (weighted UniFrac, α=1)",
    permanova: dict[str, PermanovaResult] | None = None,
) -> None:
    """Save a PCoA scatter, one panel per coloring (e.g. Disease, region), PERMANOVA R² in titles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coords, prop = pcoa_coords(distances, sample_ids, n_axes=2)
    names = list(color_groups)
    fig, axes = plt.subplots(1, len(names), figsize=(6.2 * len(names), 5.4), squeeze=False)
    for ax, name in zip(axes[0], names, strict=False):
        groups = np.asarray([str(x) for x in color_groups[name]])
        cats = sorted(set(groups))
        cmap = plt.get_cmap("tab20" if len(cats) > 10 else "tab10")
        for i, c in enumerate(cats):
            m = groups == c
            ax.scatter(coords[m, 0], coords[m, 1], s=9, alpha=0.6, color=cmap(i % cmap.N), label=c, linewidths=0)
        ax.set_xlabel(f"PCo1 ({prop[0] * 100:.1f}%)")
        ax.set_ylabel(f"PCo2 ({prop[1] * 100:.1f}%)")
        sub = name
        if permanova and name in permanova:
            pr = permanova[name]
            sub = f"{name}   PERMANOVA R²={pr.r2:.3f}, p={pr.p_value:.3f}"
        ax.set_title(sub, fontsize=10)
        if len(cats) <= 14:
            ax.legend(fontsize=6, markerscale=1.6, loc="best", frameon=False, ncol=1)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
