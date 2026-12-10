r"""Null models for phylogenetic concentration (PRD section 4.4, nulls N1/N2).

N1 (signal): within-stratum label permutation - see inference.permutation.
N2 (arrangement): keep the set of tip effects, permute them among tips *within
strata of similar abundance and prevalence*, recompute the flow on the same
topology, and recompute the concentration statistic.  N2 asks whether the
effects are phylogenetically clustered beyond what abundance structure alone
produces (abundant taxa are themselves phylogenetically clustered, so an
unstratified shuffle would overstate concentration).  Permuting tip effects
keeps sum_i delta_i = 0, so every permuted flow is a valid flow.
A second control shuffles branch lengths among edges of positive length.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from microflow.engine.architecture import coherence, concentration, gini, lorenz
from microflow.engine.space import TransportSpace
from microflow.tree.core import Tree


def abundance_prevalence_strata(
    X: np.ndarray,
    n_bins: int | None = None,
    *,
    min_group: int = 20,
    pseudo: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Integer stratum per tip from quantile bins of mean abundance x bins of prevalence.

    X should be *baseline* profiles (controls for a case-control contrast): when
    cases are included, a real clade effect raises the clade's pooled abundance,
    groups its tips into the same bin and is then partly conditioned away.
    n_bins: bins per axis (marginal quantiles); default
    max(1, min(10, floor(sqrt(n_tips / min_group)))).  Cells of the 2-D grid are
    unequal because abundance and prevalence are correlated.
    Ties (common for prevalence) are broken at random, not by tip order, which
    follows the phylogeny.  pseudo: tips placed above species (zero-length
    pseudo-tips) form their own strata, because their effects sit on internal
    edges and must not be moved onto pendant edges by the null.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    if n_bins is None:
        n_bins = int(max(1, min(10, np.floor(np.sqrt(X.shape[1] / min_group)))))
    mean = X.mean(axis=0)
    prev = (X > 0).mean(axis=0)
    jitter = rng.random(X.shape[1])

    def bins(v):
        r = np.lexsort((jitter, v)).argsort(kind="stable")
        return np.minimum((r * n_bins) // max(v.size, 1), n_bins - 1)

    out = bins(mean) * n_bins + bins(prev)
    if pseudo is not None:
        out = out * 2 + np.asarray(pseudo, dtype=int)
    return out


@dataclass
class ConcentrationTest:
    """Observed architecture statistics and their N2 null distributions.

    p_coherence: upper tail (more coherent than the arrangement null).
    p_c_upper / p_c_lower: upper / lower tail of the tip-budget concentration C_tau.
    """

    observed_coherence: float
    observed_c: float
    observed_gini: float
    null_coherence: np.ndarray
    null_c: np.ndarray
    null_gini: np.ndarray
    p_coherence: float
    p_c_upper: float
    p_c_lower: float
    tau: float

    @property
    def coherence_ratio(self) -> float:
        """Observed coherence divided by its null mean (1 = no phylogenetic coherence)."""
        m = float(np.mean(self.null_coherence))
        return self.observed_coherence / m if m > 0 else np.nan


def _tails(obs: float, null: np.ndarray) -> tuple[float, float]:
    B = null.size
    up = float((np.sum(null >= obs - 1e-12) + 1) / (B + 1))
    lo = float((np.sum(null <= obs + 1e-12) + 1) / (B + 1))
    return up, lo


def concentration_null(
    space: TransportSpace,
    tip_delta: np.ndarray,
    strata: np.ndarray,
    *,
    tau: float = 0.1,
    B: int = 999,
    seed: int = 0,
    lorenz_B: int = 199,
) -> ConcentrationTest:
    """N2 null for coherence (all B draws) and for the Lorenz statistics (first ``lorenz_B`` draws:
    the tree knapsack costs about 1 s per draw on 50,000-tip trees, and C_tau / G are descriptive)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(tip_delta, dtype=float)
    f = space.edge_values(d)
    L = lorenz(space, f)
    h_obs, c_obs, g_obs = coherence(space, f), concentration(L, tau), gini(L)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    BL = min(B, lorenz_B)
    nh, nc, ng = np.empty(B), np.empty(BL), np.empty(BL)
    for b in range(B):
        dp = d.copy()
        for g in groups:
            dp[g] = d[rng.permutation(g)]
        fb = space.edge_values(dp)
        nh[b] = coherence(space, fb)
        if b < BL:
            Lb = lorenz(space, fb)
            nc[b], ng[b] = concentration(Lb, tau), gini(Lb)
    p_h, _ = _tails(h_obs, nh)
    p_cu, p_cl = _tails(c_obs, nc)
    return ConcentrationTest(h_obs, c_obs, g_obs, nh, nc, ng, p_h, p_cu, p_cl, tau)


def branch_shuffle_null(
    space: TransportSpace, f: np.ndarray, *, tau: float = 0.1, B: int = 199, seed: int = 0
) -> ConcentrationTest:
    """Same statistics with branch lengths shuffled among edges of positive length."""
    rng = np.random.default_rng(seed)
    t = space.tree
    L = lorenz(space, f)
    h_obs, c_obs, g_obs = coherence(space, f), concentration(L, tau), gini(L)
    pos = np.flatnonzero(t.length[1:] > 0) + 1
    nh, nc, ng = np.empty(B), np.empty(B), np.empty(B)
    for b in range(B):
        ln = t.length.copy()
        ln[pos] = ln[rng.permutation(pos)]
        sp2 = TransportSpace(Tree(t.parent, ln, t.name))
        Lb = lorenz(sp2, f)
        nh[b], nc[b], ng[b] = coherence(sp2, f), concentration(Lb, tau), gini(Lb)
    p_h, _ = _tails(h_obs, nh)
    p_cu, p_cl = _tails(c_obs, nc)
    return ConcentrationTest(h_obs, c_obs, g_obs, nh, nc, ng, p_h, p_cu, p_cl, tau)


# ---------------------------------------------------------------- calibrated coherence
def coherence_rows(space: TransportSpace, F: np.ndarray) -> np.ndarray:
    """Coherence (internal-edge share of KR) for each row of a flow matrix (m, E)."""
    W = np.abs(np.atleast_2d(F)) * space.b
    tot = W.sum(axis=1)
    internal = ~space.tree.is_tip[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, W[:, internal].sum(axis=1) / tot, 0.0)


def _n2_shuffles(
    d: np.ndarray, groups: list[np.ndarray], B: int, rng: np.random.Generator
) -> np.ndarray:
    out = np.broadcast_to(d, (B, d.size)).copy()
    for g in groups:
        if g.size > 1:
            idx = rng.permuted(np.broadcast_to(g, (B, g.size)), axis=1)
            out[:, g] = d[idx]
    return out


def coherence_ratio(
    space: TransportSpace, d: np.ndarray, groups: list[np.ndarray], B: int, rng: np.random.Generator
) -> float:
    """h(A d) / mean_b h(A d_b), d_b = within-group shuffles of the tip effects (N2)."""
    h = coherence_rows(space, space.edge_values(d))[0]
    hn = coherence_rows(space, space.edge_values(_n2_shuffles(d, groups, B, rng)))
    m = float(hn.mean())
    return h / m if m > 0 else np.nan


@dataclass
class CalibratedCoherence:
    """Coherence ratio of the observed effects compared with label-permuted noise.

    ratio_obs:   h(f) / E_N2[h]   (1 = no more coherent than an abundance-matched arrangement)
    ratio_noise: the same ratio for B1 flows from within-stratum label permutations
    p:           (1 + #{ratio_noise >= ratio_obs}) / (B1 + 1)
    """

    ratio_obs: float
    ratio_noise: np.ndarray
    p: float

    @property
    def noise_median(self) -> float:
        return float(np.nanmedian(self.ratio_noise))


def calibrated_coherence(
    space: TransportSpace,
    X: np.ndarray,
    z: np.ndarray,
    strata: np.ndarray,
    covariates: np.ndarray | None,
    tip_obs: np.ndarray,
    *,
    baseline_controls: bool,
    B1: int = 199,
    B2: int = 199,
    seed: int = 0,
    pseudo: np.ndarray | None = None,
) -> CalibratedCoherence:
    r"""Calibrate the N2 coherence ratio against noise produced by the study design itself.

    Related taxa co-vary across samples, so sampling noise in the estimated tip
    effects is phylogenetically clustered and can look "coherent" under N2.  The
    observed ratio is compared with the ratios obtained after permuting the
    predictor z within strata (and re-estimating), each computed by exactly the
    same procedure as the observed one - including its N2 strata, which are
    rebuilt from the samples the permuted labels call controls.  The whole
    statistic is therefore a fixed function of (labels, data) and, under the
    global null that z is exchangeable within strata, the observed ratio is
    exchangeable with the noise ratios: p is exact.  Under an alternative a small
    p says the effect pattern is more clade-coherent than the design's own noise
    (an interpretation, not a level-alpha statement about a sub-hypothesis).
    """
    from microflow.engine.contrast import build_design, estimate

    rng = np.random.default_rng(seed)
    z = np.asarray(z, dtype=float)
    ok = np.isfinite(z)

    def ratio(zv: np.ndarray, tip: np.ndarray, s: int) -> float:
        rows = np.flatnonzero(np.isfinite(zv))
        base = rows[zv[rows] == 0] if baseline_controls else rows
        ap = abundance_prevalence_strata(
            X[base if base.size >= 10 else rows], pseudo=pseudo, seed=s
        )
        groups = [np.flatnonzero(ap == g) for g in np.unique(ap)]
        return coherence_ratio(space, np.asarray(tip, dtype=float), groups, B2, rng)

    r_obs = ratio(z, tip_obs, seed)
    noise = np.empty(B1)
    for b in range(B1):
        zp = z.copy()
        for k in np.unique(strata[ok]):
            idx = np.flatnonzero(ok & (strata == k))
            zp[idx] = rng.permutation(z[idx])
        try:
            des = build_design(zp, strata, covariates)
            tip = estimate(space, X, des, with_se=False).tip
            noise[b] = ratio(zp, tip, seed)
        except ValueError:
            noise[b] = np.nan
    valid = np.isfinite(noise)
    p = float((np.sum(noise[valid] >= r_obs - 1e-12) + 1) / (valid.sum() + 1))
    return CalibratedCoherence(float(r_obs), noise, p)
