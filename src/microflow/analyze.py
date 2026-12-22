"""End-to-end analysis of one or several contrasts on a placed profile set.

This module glues the pieces together; all mathematics lives in
``microflow.engine`` and all inference in ``microflow.inference``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as t_dist

from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.engine import architecture as arch
from microflow.engine.consensus import kr_median, shared_core
from microflow.engine.contrast import binary_label, build_design, estimate
from microflow.engine.crossfit import crossfit_kr
from microflow.engine.nosology import flow_distances, sqrt_pcoa
from microflow.engine.space import TransportSpace
from microflow.engine.transfer import transfer
from microflow.inference.hierarchy import TaxonHierarchy, build_hierarchy
from microflow.inference.multiplicity import (
    bh,
    by,
    partial_conjunction,
    partial_conjunction_directional,
    simes,
    simes_sets,
    tree_bh,
)
from microflow.inference.nulls import (
    abundance_prevalence_strata,
    calibrated_coherence,
    concentration_null,
)
from microflow.inference.permutation import run_permutations
from microflow.inference.rank import stratified_rank_test
from microflow.io.profiles import ProfileSet
from microflow.taxonomy.placement import Placement


# --------------------------------------------------------------------- data
@dataclass
class AnalysisData:
    """Profiles aggregated onto the analysis tree (one shared tree for all contrasts)."""

    samples: pd.DataFrame  # indexed by sample id
    X: np.ndarray  # (n_samples, n_tips), rows sum to 1
    placed_fraction: pd.Series  # classified mass that could be placed on the tree
    space: TransportSpace
    tip_lineage: np.ndarray  # (n_tips, 7)
    shared_rank: np.ndarray  # (n_nodes,)
    edge_label: np.ndarray  # (E,) human-readable clade label per edge
    placement: Placement


def prepare(
    profiles: ProfileSet, placement: Placement, *, min_placed_fraction: float = 0.5
) -> AnalysisData:
    feats = profiles.features["feature_id"].astype(str).to_numpy()
    Xt = placement.aggregate(profiles.X, feats)
    total = profiles.X.sum(axis=1)
    placed = np.divide(Xt.sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
    keep = placed >= min_placed_fraction
    Xt = Xt[keep]
    Xt = Xt / Xt.sum(axis=1, keepdims=True)
    space = TransportSpace(placement.tree)
    shared = arch.node_shared_rank(space, placement.tip_lineage)
    labels = edge_labels(space, placement.tip_lineage, shared)
    samples = profiles.samples.iloc[np.flatnonzero(keep)]
    return AnalysisData(
        samples,
        Xt,
        pd.Series(placed, index=profiles.samples.index),
        space,
        placement.tip_lineage,
        shared,
        labels,
        placement,
    )


def edge_labels(space: TransportSpace, tip_lineage: np.ndarray, shared: np.ndarray) -> np.ndarray:
    """Deepest taxon shared by all tips below each edge; '~' marks a partial clade of that taxon."""
    t = space.tree
    lin = np.asarray(tip_lineage, dtype=object)
    n_tax = {}
    for r in range(7):
        col = lin[:, r]
        vals, cnt = np.unique(np.array([str(x) for x in col]), return_counts=True)
        n_tax.update({(r, v): c for v, c in zip(vals, cnt, strict=True) if v})
    out = []
    for v in range(1, t.n_nodes):
        r = int(shared[v])
        first = lin[t.tip_lo[v]]
        if r == 0:
            out.append("(cross-domain)")
            continue
        name = str(first[r - 1])
        k = int(t.tip_hi[v] - t.tip_lo[v])
        full = n_tax.get((r - 1, name), k) == k
        out.append(name if full else f"~{name} [{k} tips]")
    return np.asarray(out, dtype=object)


# ----------------------------------------------------------------- designs
def predictor(samples: pd.DataFrame, spec: ContrastSpec) -> np.ndarray:
    v = samples[spec.variable]
    if spec.kind in ("binary", "paired"):
        return binary_label(v.astype(str), spec.case_values, spec.control_values)
    if spec.kind == "continuous":
        return pd.to_numeric(v, errors="coerce").to_numpy(dtype=float)
    lev = {lv: i for i, lv in enumerate(spec.levels)}
    return np.array([lev.get(str(x), np.nan) for x in v], dtype=float)


def covariate_matrix(
    samples: pd.DataFrame, columns: list[str]
) -> tuple[np.ndarray | None, list[str]]:
    if not columns:
        return None, []
    mats, names = [], []
    for c in columns:
        col = samples[c]
        num = pd.to_numeric(col, errors="coerce")
        if num.notna().sum() >= 0.9 * col.notna().sum() and col.notna().any():
            mats.append(num.to_numpy(dtype=float)[:, None])
            names.append(c)
        else:
            cats = sorted(col.dropna().astype(str).unique())
            for lev in cats[1:]:
                x = (col.astype(str) == lev).astype(float).to_numpy()
                x[col.isna().to_numpy()] = np.nan
                mats.append(x[:, None])
                names.append(f"{c}={lev}")
    return np.hstack(mats), names


# ----------------------------------------------------------------- results
@dataclass
class ContrastAnalysis:
    spec: ContrastSpec
    n_samples: int
    strata: pd.DataFrame  # per-stratum counts
    edges: pd.DataFrame  # per-edge results
    taxa: pd.DataFrame  # per-taxon (clade) results
    modules: pd.DataFrame
    depth: dict[str, float]
    summary: dict
    flow: np.ndarray
    tip_flow: np.ndarray
    p_pos: np.ndarray
    p_neg: np.ndarray


def analyze_contrast(
    data: AnalysisData,
    spec: ContrastSpec,
    aspec: AnalysisSpec,
    *,
    hierarchy: TaxonHierarchy | None = None,
    B: int | None = None,
    run_concentration: bool = True,
) -> ContrastAnalysis:
    sp = data.space
    z = predictor(data.samples, spec)
    strata = (
        data.samples[spec.stratum].astype(str).to_numpy()
        if spec.stratum
        else np.full(len(z), "all")
    )
    C, cnames = covariate_matrix(data.samples, spec.covariates)
    des = build_design(z, strata, C)
    res = estimate(sp, data.X, des, with_se=False)
    H = hierarchy if hierarchy is not None else build_hierarchy(sp, data.tip_lineage)
    mods = arch.ModuleSet.from_genera(aspec.modules, data.tip_lineage)
    Bp = B if B is not None else aspec.permutations
    perm = run_permutations(
        sp, data.X, des, res.flow, B=Bp, seed=aspec.seed, module_masks=mods.masks
    )
    # Independent filtering (Bourgon et al. 2010): branches present (non-zero mass) in fewer than
    # ``min_test_prevalence`` of the analysed samples are estimated but not tested.  Pooled
    # prevalence is invariant under the within-stratum permutations, so the tests stay exact.
    prev = edge_prevalence(sp, data.X[des_rows(des)])
    tested = prev >= aspec.min_test_prevalence
    for attr in ("p_edge", "p_edge_gpd", "p_edge_pos", "p_edge_neg"):
        v = getattr(perm, attr).astype(float).copy()
        v[~tested] = np.nan
        setattr(perm, attr, v)
    p_taxon = simes_sets(perm.p_edge_gpd, H.matrix)
    # ---- edges
    q_bh = bh(perm.p_edge_gpd)
    edges = pd.DataFrame(
        {
            "edge": np.arange(sp.n_edges),
            "clade": data.edge_label,
            "n_tips": (sp.hi - sp.lo),
            "branch_length": sp.b,
            "flow": res.flow,
            "se": perm.se_edge,
            "t": perm.t_edge,
            "z": perm.t_edge,  # alias kept for older readers
            "p": perm.p_edge,
            "p_gpd": perm.p_edge_gpd,
            "gpd_used": perm.gpd_used,
            "q_bh": q_bh,
            "q_by": by(perm.p_edge_gpd),
            "p_pos": perm.p_edge_pos,
            "p_neg": perm.p_edge_neg,
            "kr_contribution": sp.b * np.abs(res.flow),
            "prevalence": prev,
            "tested": tested,
        }
    )
    edges["top_clade"] = _top_significant(sp, res.flow, q_bh <= aspec.fdr)
    # ---- effect sizes and what the design can detect (METHODS 4.7): Wald intervals with the HC3
    # standard error and the residual degrees of freedom, and the minimum detectable effect
    df_res = max(1, sum(int(s_.rows.size - s_.Q.shape[1]) for s_ in des.strata) - 1)
    t_q = float(t_dist.ppf(1 - aspec.alpha / 2, df_res))
    mde_k = float(norm.ppf(1 - aspec.alpha / 2) + norm.ppf(POWER))
    edges["ci_low"], edges["ci_high"] = res.flow - t_q * perm.se_edge, res.flow + t_q * perm.se_edge
    edges["mde"] = mde_k * perm.se_edge
    edges["mean_mass"] = sp.edge_values(data.X[des_rows(des)].mean(axis=0)[None, :])[0]
    # ---- typical-sample consistency check (studentised stratified rank test, METHODS 4.4a)
    rows = des_rows(des)
    is_binary = spec.kind == "binary"
    if not is_binary:
        srows, rank_reason = None, "the rank check is computed for binary contrasts only"
    elif not aspec.rank_test:
        srows, rank_reason = (
            None,
            "the rank check was switched off in the design (rank_test = false)",
        )
    else:
        srows, rank_reason = rank_strata(data.samples, spec, rows, strata)
    rank_mod, rk = None, None
    if srows is not None:
        zr = z[rows]
        V = sp.edge_values(data.X[rows])
        rk = stratified_rank_test(
            V[:, tested], zr, srows, B=Bp, seed=aspec.seed + 7, weights=sp.b[tested]
        )
        if rk.n_used < RANK_MIN_USED * rows.size:
            rank_reason = (
                f"not used: only {rk.n_used} of {rows.size} samples are in strata with at least two "
                "cases and two controls"
            )
            srows, rk = None, None
    rank_ok = rk is not None
    if rank_ok:
        z_rank, p_rank, e_rank = (np.full(sp.n_edges, np.nan) for _ in range(3))
        z_rank[tested], p_rank[tested], e_rank[tested] = rk.z, rk.p, rk.rel_effect
        edges["z_rank"], edges["p_rank"], edges["q_rank"] = z_rank, p_rank, bh(p_rank)
        edges["rel_effect_rank"] = e_rank
        rank_mod = stratified_rank_test(
            data.X[rows] @ mods.masks.T.astype(float), zr, srows, B=Bp, seed=aspec.seed + 8
        )
    if is_binary:
        case_rows, ctrl_rows = rows[z[rows] == 1], rows[z[rows] == 0]
        prev1, prev0 = (
            edge_prevalence(sp, data.X[case_rows]),
            edge_prevalence(sp, data.X[ctrl_rows]),
        )
        mean_mass = edges["mean_mass"].to_numpy()
        edges["prevalence_case"], edges["prevalence_control"] = prev1, prev0
        edges["mean_mass_control"] = sp.edge_values(data.X[ctrl_rows].mean(axis=0)[None, :])[0]
        edges["possible_technical"] = technical_flag(
            mean_mass, prev1, prev0, case_rows.size, ctrl_rows.size, tested
        )
    # ---- taxa (TreeBH over the GTDB rank hierarchy)
    K = np.asarray(np.abs(res.flow)[None, :] @ H.matrix).ravel()
    tb = tree_bh(H.parent, p_taxon, aspec.fdr)
    rank_order = ["domain", "phylum", "class", "order", "family", "genus", "species"]
    net_by_rank = {}
    for r in range(7):
        col = np.array([str(x) for x in data.tip_lineage[:, r]])
        u, inv = np.unique(col, return_inverse=True)
        sums = np.bincount(inv, weights=res.tip, minlength=u.size)
        net_by_rank[r] = dict(zip(u, sums, strict=True))
    tip_mask_net = [
        float(net_by_rank[rank_order.index(rk)].get(nm, 0.0))
        for nm, rk in zip(H.names, H.ranks, strict=True)
    ]
    taxa = pd.DataFrame(
        {
            "taxon": H.names,
            "rank": H.ranks,
            "n_tips": H.n_tips,
            "net_mass_change": tip_mask_net,
            "kr_content": K,
            "p": p_taxon,
            "treebh_selected": tb.selected,
            "treebh_level": tb.level_q,
            "q_by_flat": by(p_taxon),
        }
    )
    stem = stem_edges(H.matrix, edges["mean_mass"].to_numpy())
    taxa["stem_edge"] = stem
    stem_cols = ["mean_mass", "ci_low", "ci_high", "mde"]
    if is_binary:
        stem_cols += ["mean_mass_control", "prevalence_case", "prevalence_control"]
        stem_cols += ["possible_technical"]
    for col in stem_cols:
        taxa[col] = edges[col].to_numpy()[stem]
    for col in ("flow", "se", "t", "p_gpd", "q_bh"):
        taxa[f"stem_{col}"] = edges[col].to_numpy()[stem]
    # ---- modules
    infl = arch.module_influx(res.tip, mods)
    modules = pd.DataFrame(
        {
            "module": mods.names,
            "n_tips": mods.masks.sum(1),
            "net_influx": infl,
            "internal_kr": arch.module_internal_kr(sp, res.flow, mods),
            "t": perm.t_module,
            "p": perm.p_module,
        }
    )
    if perm.se_module is not None:
        modules["se"] = perm.se_module
        modules["ci_low"] = modules["net_influx"] - t_q * perm.se_module
        modules["ci_high"] = modules["net_influx"] + t_q * perm.se_module
        modules["mde"] = mde_k * perm.se_module
        base_rows = rows[z[rows] == 0] if is_binary else rows
        modules["mean_mass_control" if is_binary else "mean_mass"] = (
            data.X[base_rows] @ mods.masks.T.astype(float)
        ).mean(axis=0)
    if rank_mod is not None:
        modules["z_rank"], modules["p_rank"] = rank_mod.z, rank_mod.p
        modules["rel_effect_rank"] = rank_mod.rel_effect
    # ---- architecture
    depth = arch.depth_profile(sp, res.flow, data.shared_rank)
    L = arch.lorenz(sp, res.flow)
    summary = {
        "contrast": spec.name,
        "kind": spec.kind,
        "n_samples": des.n_used,
        "n_strata": len(des.strata),
        "dropped_strata": des.dropped_strata,
        "covariates": cnames,
        "kr_norm": res.kr,
        "p_omnibus": perm.p_omnibus,
        "p_global_mean_shift": simes(perm.p_edge_gpd),
        "permutations": Bp,
        "low_df_strata": [
            n
            for n, st_ in zip(des.stratum_names, des.strata, strict=True)
            if st_.rows.size - st_.Q.shape[1] - 1 < 3
        ],
        "n_edges_q05": int(np.sum(q_bh <= aspec.fdr)),
        "n_taxa_treebh": int(tb.selected.sum()),
        "n_edges_tested": int(tested.sum()),
        "min_test_prevalence": aspec.min_test_prevalence,
        "rank_test": bool(rank_ok),
        "rank_test_note": rank_reason,
        "rank_test_n_samples": rk.n_used if rk is not None else None,
        "rank_test_p_method": rk.method if rk is not None else None,
        "alpha": aspec.alpha,
        "fdr": aspec.fdr,
        "p_omnibus_rank": rk.p_omnibus if rk is not None else None,
        # co-primary decision (Bonferroni over the mean and the rank omnibus tests; METHODS 4.4a)
        "p_omnibus_combined": (
            min(1.0, 2.0 * min(perm.p_omnibus, rk.p_omnibus)) if rk is not None else perm.p_omnibus
        ),
        "n_edges_q05_rank": int(np.sum(edges["q_rank"] <= aspec.fdr)) if rank_ok else None,
        "n_possible_technical": (
            int(np.sum(edges["possible_technical"] & (q_bh <= aspec.fdr)))
            + int(np.sum(taxa["possible_technical"] & taxa["treebh_selected"]))
        )
        if is_binary
        else None,
        "concentration_tau": aspec.tau,
        "concentration": arch.concentration(L, aspec.tau),
        "gini": arch.gini(L),
    }
    if spec.kind == "binary":
        summary.update(dispersion_diagnostic(sp, data.X, z, des))
    summary["power"] = power_summary(edges, taxa, aspec.alpha, df_res, int(tested.sum()), is_binary)
    if aspec.crossfit_splits:
        m, _ = crossfit_kr(
            sp,
            data.X,
            z,
            strata,
            C,
            n_splits=aspec.crossfit_splits,
            seed=aspec.seed,
            paired=spec.kind == "paired",
        )
        summary["kr_norm_crossfit"] = m
    if run_concentration:
        rows = des_rows(des)
        binary = spec.kind in ("binary", "paired")
        base = rows[z[rows] == 0] if binary else rows
        pseudo = np.array([str(n).startswith("@") for n in sp.tree.tip_names])
        ap = abundance_prevalence_strata(
            data.X[base if base.size >= 10 else rows], pseudo=pseudo, seed=aspec.seed
        )
        ct = concentration_null(
            sp, res.tip, ap, tau=aspec.tau, B=aspec.concentration_permutations, seed=aspec.seed
        )
        summary.update(
            {
                "coherence": ct.observed_coherence,
                "coherence_ratio_N2": ct.coherence_ratio,
                "coherence_p_N2": ct.p_coherence,
                "concentration_p_upper_N2": ct.p_c_upper,
                "concentration_p_lower_N2": ct.p_c_lower,
            }
        )
        cc = calibrated_coherence(
            sp,
            data.X,
            z,
            strata,
            C,
            res.tip,
            baseline_controls=binary,
            B1=aspec.coherence_permutations,
            B2=aspec.coherence_permutations,
            seed=aspec.seed + 1,
            pseudo=pseudo,
        )
        summary.update(
            {"coherence_ratio_noise_median": cc.noise_median, "coherence_p_calibrated": cc.p}
        )
    st = pd.DataFrame(
        {
            "stratum": des.stratum_names,
            "n": [s.rows.size for s in des.strata],
            "n_case": [int(np.sum(z[s.rows] == 1)) for s in des.strata]
            if spec.kind == "binary"
            else np.nan,
            "covariates_used": [",".join(cnames[j] for j in s.covariates_used) for s in des.strata],
            "complete_case_dropped_cases": [
                int(np.sum(z[s.complete_case_dropped] == 1)) for s in des.strata
            ],
            "complete_case_dropped_controls": [
                int(np.sum(z[s.complete_case_dropped] == 0)) for s in des.strata
            ],
        }
    )
    summary.update(transfer(data, des, spec, aspec, res, taxa))
    return ContrastAnalysis(
        spec,
        des.n_used,
        st,
        edges,
        taxa,
        modules,
        depth,
        summary,
        res.flow,
        res.tip,
        perm.p_edge_pos,
        perm.p_edge_neg,
    )


POWER = 0.8  # power used for the minimum detectable effect
MDE_MIN_CONTROL_MASS = (
    1e-3  # genera below 0.1 % mean relative abundance in controls are not summarised
)


def power_summary(
    edges: pd.DataFrame,
    taxa: pd.DataFrame,
    alpha: float,
    df_res: int,
    m_tested: int,
    binary: bool,
) -> dict:
    """What the design can detect (METHODS 4.7): minimum detectable effects with power 0.8.

    For one branch the MDE is (z_{1-alpha/2} + z_{0.8}) * SE (normal approximation, HC3 SE of this
    data set).  A lineage named in advance needs that change; picking it out among the ``m_tested``
    branches needs about ``discovery_factor`` times as much (Bonferroni bound for a single true
    effect).  MDEs shrink with the square root of the sample size (fixed case fraction).
    """
    za, zb = float(norm.ppf(1 - alpha / 2)), float(norm.ppf(POWER))
    disc = (
        float((norm.ppf(1 - alpha / (2 * max(m_tested, 1))) + zb) / (za + zb)) if m_tested else 1.0
    )
    out = {
        "power": POWER,
        "alpha": alpha,
        "df_residual": int(df_res),
        "branches_tested": int(m_tested),
        "discovery_factor": disc,
        "scale_with_sample_size": {"x1": 1.0, "x2": 2**-0.5, "x4": 0.5},
    }
    if not binary or "mean_mass_control" not in taxa:
        return out
    g = taxa[(taxa["rank"] == "genus") & (taxa["mean_mass_control"] >= MDE_MIN_CONTROL_MASS)]
    g = g[np.isfinite(g["mde"]) & (g["mde"] > 0)]
    if not len(g):
        return out
    rel = (g["mde"] / g["mean_mass_control"]).to_numpy()
    out["n_genera"] = int(len(g))
    out["median_relative_mde_genus"] = float(np.median(rel))
    # total sample size factor at which the median genus could be detected if it doubled
    out["sample_size_factor_for_doubling"] = float(max(np.median(rel), 0.0) ** 2)
    top = g.sort_values("mean_mass_control", ascending=False).head(5)
    out["examples"] = [
        {
            "taxon": str(r["taxon"]),
            "mean_control": float(r["mean_mass_control"]),
            "mde": float(r["mde"]),
            "fold_detectable": float((r["mean_mass_control"] + r["mde"]) / r["mean_mass_control"]),
        }
        for _, r in top.iterrows()
    ]
    return out


def dispersion_diagnostic(sp: TransportSpace, X: np.ndarray, z: np.ndarray, des) -> dict:
    """Within-stratum dispersion of cases vs controls (PERMDISP-like, KR distance to the group mean).

    Studentised edge tests are reliable when groups differ in dispersion unless groups are also
    small, skewed and unbalanced (METHODS section 13); this diagnostic lets the report flag that case.
    """
    ratios, weights, n1, n = [], [], 0, 0
    for st in des.strata:
        zk = z[st.rows]
        d = {}
        for g in (0.0, 1.0):
            rows = st.rows[zk == g]
            if rows.size < 3:
                break
            dev = X[rows] - X[rows].mean(axis=0)
            d[g] = float(np.mean(np.abs(sp.edge_values(dev)) @ sp.b))
        if len(d) == 2 and d[0.0] > 0:
            ratios.append(d[1.0] / d[0.0])
            weights.append(st.ss)
        n1 += int(np.sum(zk == 1))
        n += zk.size
    if not ratios:
        return {}
    lr = np.log(np.asarray(ratios))
    ratio = float(np.exp(np.average(lr, weights=weights)))
    frac = n1 / n if n else np.nan
    flag = bool(ratio > 2 or ratio < 0.5)
    return {
        "dispersion_ratio_case_vs_control": ratio,
        "case_fraction": frac,
        "dispersion_warning": flag,
    }


def _is_numeric(col: pd.Series) -> bool:
    num = pd.to_numeric(col, errors="coerce")
    return bool(num.notna().sum() >= 0.9 * col.notna().sum() and col.notna().any())


RANK_MIN_USED = 0.5  # the rank check needs at least half of the samples in usable strata
RANK_BINS_ONE = 3  # quantile groups for a single continuous covariate (tertiles) ...
RANK_BINS_MANY = 2  # ... and per covariate when there are several (median splits)


def rank_strata(
    samples: pd.DataFrame, spec: ContrastSpec, rows: np.ndarray, strata: np.ndarray
) -> tuple[list[np.ndarray] | None, str]:
    """Strata for the rank check: the design strata crossed with every covariate.

    Categorical covariates enter with their levels.  A continuous covariate is cut into quantile
    groups *within each design stratum* (tertiles for one continuous covariate, median splits for
    several), computed from the covariate alone, so permutations within the resulting cells keep
    the test exact under exchangeability; the adjustment for the covariate is approximate (residual
    variation within a group is not removed).  Samples with a missing covariate are left out.
    Returns positions into ``rows`` per cell (cells with at least 2 samples) and a note.
    """
    covs = list(spec.covariates or [])
    numeric = [c for c in covs if _is_numeric(samples[c])]
    base = pd.Series(strata[rows].astype(str), index=np.arange(rows.size))
    key = base.copy()
    ok = np.ones(rows.size, dtype=bool)
    g = RANK_BINS_ONE if len(numeric) == 1 else RANK_BINS_MANY
    for c in covs:
        v = samples[c].iloc[rows].reset_index(drop=True)
        ok &= v.notna().to_numpy()
        if c in numeric:
            num = pd.to_numeric(v, errors="coerce")
            lab = pd.Series("na", index=v.index)
            for s_ in pd.unique(base):
                m = (base == s_) & num.notna()
                k = int(min(g, m.sum()))
                if k >= 2:
                    lab[m] = pd.qcut(num[m].rank(method="first"), k, labels=False).astype(str)
                elif m.any():
                    lab[m] = "0"
            key = key + f"|{c}=q" + lab
        else:
            key = key + "|" + v.astype(str)
    groups = [np.flatnonzero((key == k).to_numpy() & ok) for k in pd.unique(key[ok])]
    parts = [c for c in covs if c not in numeric]
    if numeric:
        word = "tertiles" if g == 3 else "halves (median split)"
        parts.append(f"{word} of {', '.join(numeric)} within each stratum")
    note = "computed within study strata" + (" crossed with " + "; ".join(parts) if parts else "")
    return [x for x in groups if x.size >= 2], note


TECHNICAL_MAX_MASS = 1e-4  # mean relative abundance below 0.01 % ...
TECHNICAL_MIN_PREV_GAP = 0.3  # ... and a difference in presence of at least 30 percentage points


TECHNICAL_FDR = 0.05  # ... and a presence difference that survives BH (Fisher exact, rare edges)


def technical_flag(
    mean_mass: np.ndarray,
    prev_case: np.ndarray,
    prev_control: np.ndarray,
    n_case: int | None = None,
    n_control: int | None = None,
    tested: np.ndarray | None = None,
) -> np.ndarray:
    """Lineages that are rare and differ between groups mainly in *presence*.

    Such differences are typical of processing batches and reagent contamination (traces of a
    lineage in one batch only) rather than of host biology. Rule: mean relative abundance below
    0.01 %, a presence gap of at least 30 percentage points and, when the group sizes are given, a
    presence difference significant by Fisher's exact test after BH over all rare tested edges
    (so that random splits of small groups are not flagged). A descriptive flag, not a test of origin.
    """
    from scipy.stats import fisher_exact

    mean_mass, p1, p0 = (np.asarray(v, dtype=float) for v in (mean_mass, prev_case, prev_control))
    flag = (mean_mass < TECHNICAL_MAX_MASS) & (np.abs(p1 - p0) >= TECHNICAL_MIN_PREV_GAP)
    if n_case is None or n_control is None:
        return flag
    fam = (mean_mass < TECHNICAL_MAX_MASS) & (tested if tested is not None else True)
    m = int(np.sum(fam))
    idx = np.flatnonzero(flag & fam)
    out = np.zeros(flag.size, dtype=bool)
    if m == 0 or idx.size == 0:
        return out
    a, b = np.rint(p1[idx] * n_case).astype(int), np.rint(p0[idx] * n_control).astype(int)
    pf = np.array(
        [
            fisher_exact([[ai, n_case - ai], [bi, n_control - bi]])[1]
            for ai, bi in zip(a, b, strict=True)
        ]
    )
    # BH over the m rare tested edges; edges below the gap threshold count as p = 1 (conservative)
    o = np.argsort(pf)
    q = np.minimum.accumulate((pf[o] * m / np.arange(1, idx.size + 1))[::-1])[::-1]
    out[idx[o]] = q <= TECHNICAL_FDR
    return out


def stem_edges(membership, mean_mass: np.ndarray) -> np.ndarray:
    """For each taxon (column of the edge x taxon membership matrix) the member edge with most mass."""
    import scipy.sparse as sps

    M = sps.csc_matrix(membership)
    out = np.zeros(M.shape[1], dtype=np.int64)
    for j in range(M.shape[1]):
        r = M.indices[M.indptr[j] : M.indptr[j + 1]]
        if r.size:
            out[j] = r[np.argmax(mean_mass[r])]
    return out


def edge_prevalence(sp: TransportSpace, X: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Fraction of samples in which each branch carries non-zero mass."""
    cnt = np.zeros(sp.n_edges)
    for i in range(0, X.shape[0], chunk):
        cnt += (sp.edge_values((X[i : i + chunk] > 0).astype(float)) > 0).sum(axis=0)
    return cnt / max(X.shape[0], 1)


def des_rows(des) -> np.ndarray:
    return np.concatenate([s.rows for s in des.strata])


def _top_significant(sp: TransportSpace, f: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Significant edges whose nearest significant ancestor is absent or of opposite sign."""
    t = sp.tree
    out = np.zeros(sp.n_edges, dtype=bool)
    for e in np.flatnonzero(sig):
        v = e + 1
        u = int(t.parent[v])
        top = True
        while u > 0:
            if sig[u - 1]:
                top = np.sign(f[u - 1]) != np.sign(f[e])
                break
            u = int(t.parent[u])
        out[e] = top
    return out


@dataclass
class MultiAnalysis:
    contrasts: dict[str, ContrastAnalysis]
    consensus_lp: dict
    consensus_core: dict
    shared_edges: pd.DataFrame
    distances: pd.DataFrame
    pcoa: pd.DataFrame
    extras: dict = field(default_factory=dict)


def analyze_many(data: AnalysisData, aspec: AnalysisSpec, **kw) -> MultiAnalysis:
    H = build_hierarchy(data.space, data.tip_lineage)
    res = {c.name: analyze_contrast(data, c, aspec, hierarchy=H, **kw) for c in aspec.contrasts}
    # Consensus, distances and nosology compare flows in the same unit: the
    # stratum-weighted case-minus-control difference in relative mass.  Continuous
    # and ordinal contrasts are per-unit slopes and are therefore left out.
    names = [n for n in res if res[n].spec.kind in ("binary", "paired")]
    excluded = [n for n in res if n not in names]
    sp = data.space
    D = len(names)
    F = np.vstack([res[n].flow for n in names]) if D else np.zeros((0, sp.n_edges))
    out_lp, out_core = {}, {}
    shared = pd.DataFrame({"edge": np.arange(sp.n_edges), "clade": data.edge_label})
    if D >= 2:
        lp = kr_median(sp, F)
        core = shared_core(sp, F)
        out_lp = {
            "shared_fraction": lp.shared_fraction,
            "objective": lp.objective,
            "v0": lp.v0,
            "conservation_residual": lp.conservation_residual,
            "kr_norm": float(sp.kr_norm(lp.g)),
        }
        out_core = {
            "shared_fraction": core.shared_fraction,
            "kr_norm": float(sp.kr_norm(core.g)),
            "conservation_residual": core.conservation_residual,
        }
        shared["g_lp"] = lp.g
        shared["g_core"] = core.g
        u = aspec.pc_u or int(np.ceil(D / 2))
        # untested branches (independent filtering) count as p = 1 for partial conjunction (conservative)
        Ppos = np.nan_to_num(np.vstack([res[n].p_pos for n in names]), nan=1.0)
        Pneg = np.nan_to_num(np.vstack([res[n].p_neg for n in names]), nan=1.0)
        p_dir, sign = partial_conjunction_directional(Ppos, Pneg, u)
        shared["pc_u"] = u
        shared["p_pc_directional"] = p_dir
        shared["direction"] = sign
        shared["q_pc"] = bh(p_dir)
        shared["q_pc_by"] = by(p_dir)
        P2 = np.nan_to_num(np.vstack([res[n].edges["p_gpd"].to_numpy() for n in names]), nan=1.0)
        shared["p_pc_any"] = partial_conjunction(P2, u)
    delta = flow_distances(sp, F) if D else np.zeros((0, 0))
    dist = pd.DataFrame(delta, index=names, columns=names)
    extras = {"consensus_contrasts": names, "excluded_from_consensus": excluded}
    if D >= 3:
        pc = sqrt_pcoa(delta, k=2)
        pco = pd.DataFrame(pc.coords, index=names, columns=["PCo1", "PCo2"])
        extras.update(pcoa_explained=pc.explained.tolist(), pcoa_min_eigenvalue=pc.min_eigenvalue)
    else:
        pco = pd.DataFrame(index=names)
    return MultiAnalysis(res, out_lp, out_core, shared, dist, pco, extras)
