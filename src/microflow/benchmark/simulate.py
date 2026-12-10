r"""Signal-implantation benchmark on real profiles (PRD section 10.1; after SIMBA, Wirbel et al. 2024).

Real control profiles keep the true correlation, sparsity and study structure of
microbiome data.  Pseudo-cases are drawn at random *within each study*; for
power scenarios a signal is implanted into the pseudo-cases only:

* abundance scaling: the relative abundance of every tip in the target set S is
  multiplied by ``fold`` in pseudo-cases, then profiles are renormalised;
* optional prevalence shift: a fraction ``prevalence_shift`` of the zero entries
  of S in pseudo-cases receive values resampled from the non-zero entries of the
  same tip.

Targets are either a whole clade (phylogenetically coherent) or the same number
of tips drawn from outside that clade with matched mean abundance (scattered).

Null scenarios that are *not* exchangeable by construction:

* ``hetero_null``: pseudo-cases (``case_fraction``, e.g. 0.25) are shrunk towards
  their stratum mean, x' = 0.3 x + 0.7 xbar: same expected profile, about 11-fold
  smaller variance than controls (tests the mean null under unequal dispersion);
* ``confounded_null``: z depends on the relative abundance c of one abundant genus
  (logistic, within strata) and on nothing else, so z and the profiles are
  independent given c; with ``adjust`` the analysis adjusts for c (tests the
  covariate machinery), without it the confounding should be detected.

Ground truth.  Renormalisation makes every tip change a little, so "truly
non-null" is defined through the population flow
:math:`f^{\mathrm{true}} = A\,\overline{(\mathrm{implant}(x)-x)}` computed on the same samples:
an edge is a true positive if :math:`\lvert f^{\mathrm{true}}_e\rvert \ge \eta\max_e\lvert f^{\mathrm{true}}_e\rvert`
(default :math:`\eta = 0.05`), and edges below that threshold count as false discoveries.  Under
``fold = 1`` there is no signal and any discovery is false.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from microflow.analyze import AnalysisData, analyze_contrast
from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.engine.space import TransportSpace
from microflow.inference.hierarchy import TaxonHierarchy, build_hierarchy


@dataclass
class Scenario:
    name: str
    fold: float = 1.0
    target: str = "clade"  # clade | scattered | none | hetero_null | confounded_null
    adjust: bool = False  # confounded_null: adjust for the confounder
    rank: str = "genus"  # target clade rank when target != none
    prevalence_shift: float = 0.0
    case_fraction: float = 0.5


def pseudo_labels(strata: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Random case/control labels with ``frac`` cases inside every stratum."""
    z = np.zeros(strata.size)
    for s in np.unique(strata):
        idx = rng.permutation(np.flatnonzero(strata == s))
        z[idx[: int(round(frac * idx.size))]] = 1.0
    return z


def implant(
    X: np.ndarray,
    cases: np.ndarray,
    target: np.ndarray,
    fold: float,
    rng: np.random.Generator,
    prevalence_shift: float = 0.0,
) -> np.ndarray:
    Y = np.array(X, dtype=float, copy=True)
    rows = np.flatnonzero(cases)
    if prevalence_shift > 0:
        for j in target:
            nz = Y[:, j][Y[:, j] > 0]
            zero_rows = rows[Y[rows, j] == 0]
            if nz.size and zero_rows.size:
                pick = zero_rows[rng.random(zero_rows.size) < prevalence_shift]
                Y[pick, j] = rng.choice(nz, size=pick.size)
    Y[np.ix_(rows, target)] *= fold
    return Y / Y.sum(axis=1, keepdims=True)


def candidate_clades(
    data: AnalysisData, rank: str, *, min_tips: int = 3, max_tips: int = 60, min_mean: float = 1e-3
) -> list[str]:
    """Taxa at ``rank`` with a reasonable size and abundance (targets for implantation)."""
    r = ["domain", "phylum", "class", "order", "family", "genus", "species"].index(rank)
    col = np.array([str(x) for x in data.tip_lineage[:, r]])
    mean = data.X.mean(axis=0)
    out = []
    for t in sorted(set(col) - {""}):
        m = col == t
        if min_tips <= m.sum() <= max_tips and mean[m].sum() >= min_mean:
            out.append(t)
    return out


def target_tips(
    data: AnalysisData, scenario: Scenario, rng: np.random.Generator
) -> tuple[np.ndarray, str]:
    r = ["domain", "phylum", "class", "order", "family", "genus", "species"].index(scenario.rank)
    col = np.array([str(x) for x in data.tip_lineage[:, r]])
    cands = candidate_clades(data, scenario.rank)
    if not cands:
        raise ValueError(f"no candidate clades at rank {scenario.rank}")
    taxon = cands[int(rng.integers(len(cands)))]
    clade = np.flatnonzero(col == taxon)
    if scenario.target == "clade":
        return clade, taxon
    # scattered: same number of tips outside the clade, matched on mean abundance rank
    mean = data.X.mean(axis=0)
    outside = np.setdiff1d(np.arange(mean.size), clade)
    order = outside[np.argsort(mean[outside])]
    ranks = np.searchsorted(np.sort(mean[outside]), mean[clade])
    pick = set()
    for k in ranks:
        k = int(np.clip(k + rng.integers(-3, 4), 0, order.size - 1))
        while order[k] in pick:
            k = (k + 1) % order.size
        pick.add(order[k])
    return np.array(sorted(pick)), f"scattered({taxon})"


def true_flow(space: TransportSpace, X: np.ndarray, Y_if_case: np.ndarray) -> np.ndarray:
    return space.edge_values((Y_if_case - X).mean(axis=0))


def run_replicate(
    data: AnalysisData,
    strata: np.ndarray,
    scenario: Scenario,
    seed: int,
    *,
    B: int = 999,
    fdr: float = 0.05,
    eta: float = 0.05,
    coherence: bool = False,
    hierarchy: TaxonHierarchy | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    z = pseudo_labels(strata, scenario.case_fraction, rng)
    X = data.X
    info = {
        "scenario": scenario.name,
        "seed": seed,
        "fold": scenario.fold,
        "target": scenario.target,
        "rank": scenario.rank,
    }
    cov = None
    if scenario.target == "hetero_null":
        Xs = X.copy()
        for k in np.unique(strata):
            rows = np.flatnonzero((strata == k) & (z == 1))
            Xs[rows] = 0.3 * X[rows] + 0.7 * X[strata == k].mean(axis=0)
        truth = np.zeros(data.space.n_edges, dtype=bool)
    elif scenario.target == "confounded_null":
        gcol = np.array([str(x) for x in data.tip_lineage[:, 5]])
        mean = X.mean(axis=0)
        gen = max(set(gcol) - {""}, key=lambda g: mean[gcol == g].sum())
        c = X[:, gcol == gen].sum(axis=1)
        zc = (c - c.mean()) / c.std()
        z = (rng.random(z.size) < 1 / (1 + np.exp(-1.5 * zc))).astype(float)
        Xs, truth = X, np.zeros(data.space.n_edges, dtype=bool)
        cov = c
        info.update(confounder_genus=gen, adjusted=scenario.adjust)
    if scenario.target in ("hetero_null", "confounded_null"):
        pass
    elif scenario.target != "none" and scenario.fold != 1.0:
        S, taxon = target_tips(data, scenario, rng)
        Y_all = implant(
            X, np.ones(X.shape[0], dtype=bool), S, scenario.fold, rng, scenario.prevalence_shift
        )
        Xs = np.where(z[:, None] == 1, Y_all, X)
        ft = true_flow(data.space, X, Y_all)
        truth = np.abs(ft) >= eta * np.abs(ft).max()
        info.update(
            taxon=taxon, n_target_tips=int(S.size), target_mass=float(X[:, S].sum(1).mean())
        )
    elif scenario.target == "none" or scenario.fold == 1.0:
        Xs, truth = X, np.zeros(data.space.n_edges, dtype=bool)
    samples = pd.DataFrame(
        {"g": np.where(z == 1, "case", "control"), "stratum": strata}, index=data.samples.index
    )
    if cov is not None:
        samples["c"] = cov
    d2 = AnalysisData(
        samples,
        Xs,
        data.placed_fraction,
        data.space,
        data.tip_lineage,
        data.shared_rank,
        data.edge_label,
        data.placement,
    )
    spec = ContrastSpec(
        name=scenario.name,
        variable="g",
        case_values=["case"],
        control_values=["control"],
        stratum="stratum",
        covariates=["c"] if (cov is not None and scenario.adjust) else [],
    )
    aspec = AnalysisSpec(
        contrasts=[spec],
        permutations=B,
        fdr=fdr,
        crossfit_splits=0,
        concentration_permutations=99,
        coherence_permutations=99,
        seed=seed,
    )
    ca = analyze_contrast(d2, spec, aspec, hierarchy=hierarchy, run_concentration=coherence)
    sel = ca.edges["q_bh"].to_numpy() <= fdr
    sel_by = ca.edges["q_by"].to_numpy() <= fdr
    n_sel = int(sel.sum())
    fd = int(np.sum(sel & ~truth))
    info.update(
        p_omnibus=ca.summary["p_omnibus"],
        n_selected=n_sel,
        false_discoveries=fd,
        fdp=fd / n_sel if n_sel else 0.0,
        fdp_by=float(np.sum(sel_by & ~truth) / max(sel_by.sum(), 1)),
        n_true=int(truth.sum()),
        power=float(np.sum(sel & truth) / truth.sum()) if truth.any() else np.nan,
        any_true_detected=bool(np.any(sel & truth)) if truth.any() else False,
        edge_p_ks=float(_ks_uniform(ca.edges["p_gpd"].to_numpy()))
        if scenario.fold == 1.0
        else np.nan,
        edge_rejection_05=float(np.mean(ca.edges["p_gpd"].to_numpy() <= 0.05)),
        n_taxa_treebh=ca.summary["n_taxa_treebh"],
    )
    if coherence:
        info.update(
            coherence_p_calibrated=ca.summary.get("coherence_p_calibrated"),
            coherence_ratio_N2=ca.summary.get("coherence_ratio_N2"),
            coherence_p_N2=ca.summary.get("coherence_p_N2"),
        )
    return info


def _ks_uniform(p: np.ndarray) -> float:
    """KS distance of p-values from Uniform(0,1) (discreteness makes small departures expected)."""
    p = np.sort(p[np.isfinite(p)])
    n = p.size
    if n == 0:
        return np.nan
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - p), np.max(p - (i - 1) / n)))


def run_benchmark(
    data: AnalysisData,
    strata: np.ndarray,
    scenarios: list[Scenario],
    n_rep: int,
    *,
    B: int = 999,
    seed: int = 0,
    coherence: bool = False,
    progress=None,
) -> pd.DataFrame:
    rows = []
    H = build_hierarchy(data.space, data.tip_lineage)
    for sc in scenarios:
        base = zlib.crc32(sc.name.encode()) % 100_003
        for r in range(n_rep):
            rows.append(
                run_replicate(
                    data, strata, sc, seed + base + 1000 * r, B=B, coherence=coherence, hierarchy=H
                )
            )
            if progress:
                progress(sc.name, r)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("scenario")
    out = g.agg(
        n_rep=("seed", "size"),
        fold=("fold", "first"),
        target=("target", "first"),
        rank=("rank", "first"),
        omnibus_reject=("p_omnibus", lambda p: float(np.mean(np.asarray(p) <= 0.05))),
        mean_fdp=("fdp", "mean"),
        mean_fdp_by=("fdp_by", "mean"),
        any_discovery=("n_selected", lambda n: float(np.mean(np.asarray(n) > 0))),
        edge_rejection_05=("edge_rejection_05", "mean"),
        power=("power", "mean"),
        detect_rate=("any_true_detected", "mean"),
    )
    if "coherence_p_calibrated" in df:
        out["coherence_reject"] = g["coherence_p_calibrated"].apply(
            lambda p: float(np.mean(np.asarray(p) <= 0.05))
        )
    return out.reset_index()
