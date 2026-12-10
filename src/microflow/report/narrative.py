"""Deterministic plain-language sentences built from run numbers (no LLM).

Rules
* Only numbers present in the inputs are shown (formatted, never re-estimated).  Ranking and
  selecting rows (e.g. "the largest shift") is allowed; computing new statistics is not.
* Flows are *relative* abundance differences: words are "higher/lower relative abundance",
  never "more/fewer bacteria".
* Every clade-level statement carries its q-value; every test statement its p-value.
* Wording is associational ("is associated with", "differs"), never causal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microflow.report.common import (
    DEPTH_ORDER,
    DEPTH_WORDS,
    RANKS,
    ContrastContext,
    direction_words,
    fmt_int,
    fmt_num,
    fmt_p,
    fmt_pp,
    fmt_share,
    is_num,
    readable,
    strip_rank,
)

__all__ = [
    "overview",
    "contrast_summary",
    "shared_summary",
    "caveats",
    "verdict",
    "reference_name",
    "most_specific",
    "consensus_contrasts",
]


# ------------------------------------------------------------------ helpers
def verdict(p, alpha: float = 0.05) -> str:
    """Plain-language reading of a p-value at the run's significance level ``alpha``."""
    if not is_num(p):
        return "could not be tested"
    p = float(p)
    if p <= min(0.001, alpha / 50):
        return "is statistically very clear"
    if p <= alpha:
        return "is statistically clear"
    if p <= 2 * alpha:
        return "is borderline (weak evidence)"
    return "cannot be distinguished from chance"


def reference_name(ref) -> str:
    if ref is None or str(ref).strip() == "":
        return "reference"
    s = str(ref).strip()
    if s.isdigit() or (s[:1] in "rR" and s[1:].isdigit()):
        return f"GTDB r{s.lstrip('rR')}"
    if s.lower().startswith("gtdb"):
        return s
    return s


def _plural(n, word: str, plural: str | None = None) -> str:
    one = is_num(n) and int(n) == 1
    return f"{fmt_int(n)} {word if one else (plural or word + 's')}"


def _rel(sign: float, ctx: ContrastContext | None) -> str:
    """'higher relative abundance in cases' etc."""
    w = direction_words(sign, ctx)
    head, _, tail = w.partition(" ")
    return f"{head} relative abundance {tail}".strip()


def _floor_note(p, B) -> str:
    if is_num(p) and is_num(B) and float(B) > 0 and float(p) <= 1.0 / (float(B) + 1.0) * (1 + 1e-9):
        return f"; this is the smallest p-value attainable with {fmt_int(B)} permutations"
    return ""


def _stratum_word(n, ctx: ContrastContext | None) -> str:
    col = (ctx.stratum or "").lower() if ctx else ""
    if ctx and ctx.kind == "paired":
        return _plural(n, "subject")
    if any(k in col for k in ("study", "cohort", "dataset", "project", "bioproject")):
        return _plural(n, "study", "studies")
    if any(k in col for k in ("batch", "run", "plate", "center", "centre", "site")):
        return _plural(n, "batch", "batches")
    return _plural(n, "stratum", "strata")


def _sig_edges(edges: pd.DataFrame | None, fdr: float) -> pd.DataFrame:
    if edges is None or not len(edges) or "q_bh" not in edges:
        return pd.DataFrame(columns=["clade", "flow", "q_bh", "kr_contribution"])
    q = pd.to_numeric(edges["q_bh"], errors="coerce")
    m = q <= fdr
    if "top_clade" in edges:
        m &= edges["top_clade"].astype(bool)
    out = edges[m]
    if "kr_contribution" in out:
        out = out.sort_values("kr_contribution", ascending=False, kind="stable")
    return out


def most_specific(taxa: pd.DataFrame) -> pd.DataFrame:
    """Deepest-rank first; drop a taxon when a deeper one covers exactly the same tips (e.g. a
    family with a single genus), so chains of identical clades are reported once."""
    t = taxa.copy()
    t["_depth"] = [RANKS.index(r) if r in RANKS else -1 for r in t["rank"]]
    sort_cols = ["_depth"] + (["kr_content"] if "kr_content" in t else [])
    t = t.sort_values(sort_cols, ascending=False, kind="stable")
    if {"n_tips", "net_mass_change"} <= set(t.columns):
        key = list(
            zip(
                t["n_tips"],
                pd.to_numeric(t["net_mass_change"], errors="coerce").round(12),
                strict=True,
            )
        )
        t = t[~pd.Series(key, index=t.index).duplicated(keep="first")]
    return t.drop(columns="_depth")


# ------------------------------------------------------------------ overview
def overview(summary_json: dict, manifest: dict | None = None) -> list[str]:
    """Run-level sentences: what was compared, on which tree, and a one-line verdict per contrast."""
    s = summary_json or {}
    cons = s.get("contrasts", {}) or {}
    names = list(cons)
    ref = reference_name((manifest or {}).get("reference"))
    spec = (manifest or {}).get("spec") or {}
    alpha = float(spec.get("alpha") or 0.05)
    fdr = float(spec.get("fdr") or alpha)
    out = []
    listing = ", ".join(f"“{n}”" for n in names) if names else "no contrasts"
    out.append(
        f"This run compares {_plural(len(names), 'contrast')} ({listing}) using "
        f"{fmt_int(s.get('n_samples_total'))} samples whose taxa were placed on the {ref} tree "
        f"({fmt_int(s.get('n_tips'))} tips, {fmt_int(s.get('n_edges'))} branches)."
    )
    if is_num(s.get("placed_fraction_median")):
        out.append(
            f"For the median sample, {fmt_share(s.get('placed_fraction_median'))} of the classified "
            f"abundance could be placed on the tree (10th percentile: {fmt_share(s.get('placed_fraction_p10'))}); "
            "abundances were re-scaled to sum to 100% over the placed taxa, so all results are "
            "relative abundances."
        )
    for n in names:
        c = cons[n]
        po = _p_overall(c)
        out.append(
            f"{n}: the overall difference {verdict(po, alpha)} (omnibus p = {fmt_p(po)}, "
            f"significance level {alpha:g}); "
            f"{_plural(c.get('n_edges_q05'), 'branch', 'branches')} changed at FDR {fmt_share(fdr)} and "
            f"{_plural(c.get('n_taxa_treebh'), 'named taxon', 'named taxa')} were selected by TreeBH."
        )
    return out


# ------------------------------------------------------------------ one contrast
def contrast_summary(
    summary: dict,
    edges: pd.DataFrame | None,
    taxa: pd.DataFrame | None,
    *,
    ctx: ContrastContext | None = None,
    modules: pd.DataFrame | None = None,
    n_top: int = 4,
    n_taxa: int = 6,
) -> list[str]:
    """Plain-language sentences for one contrast from its summary dict and tables."""
    s = summary or {}
    fdr = ctx.fdr if ctx else 0.05
    alpha = ctx.alpha if ctx else 0.05
    per = ctx.per_unit if ctx else ""
    comparison = ctx.comparison if ctx else "between cases and controls"
    out: list[str] = []
    n_strata = s.get("n_strata")
    B = s.get("permutations")
    if is_num(n_strata) and int(n_strata) > 1:
        lead = f"Across {_stratum_word(n_strata, ctx)} ({_plural(s.get('n_samples'), 'sample')})"
    else:
        lead = f"In {_plural(s.get('n_samples'), 'sample')} analysed as one group"
    if is_num(s.get("p_omnibus_rank")):
        pc = s.get("p_omnibus_combined")
        out.append(
            f"{lead}, the overall difference in microbial profiles {comparison} {verdict(pc, alpha)} "
            f"(p = {fmt_p(pc)} at significance level {alpha:g}). This is the smaller of two "
            f"omnibus permutation tests of any difference, doubled: one built on the mean flow of "
            f"relative abundance along the tree (p = {fmt_p(s.get('p_omnibus'))}) and one on "
            f"within-stratum ranks (p = {fmt_p(s.get('p_omnibus_rank'))}); {fmt_int(B)} permutations"
            f"{_floor_note(min(float(s['p_omnibus']), float(s['p_omnibus_rank'])), B)}. Both ask "
            "whether the profiles of the two groups could have come from the same distribution, so "
            "they react to a shift and to a difference in spread; the branch-level results below "
            "say where and how."
        )
    else:
        out.append(
            f"{lead}, the overall difference in microbial profiles {comparison} "
            f"{verdict(s.get('p_omnibus'), alpha)} (omnibus permutation test of any difference in "
            f"distribution, p = {fmt_p(s.get('p_omnibus'))} at significance level {alpha:g}, "
            f"{fmt_int(B)} permutations{_floor_note(s.get('p_omnibus'), B)})."
        )
    po, n, fr = _p_overall(s), s.get("n_samples"), s.get("case_fraction")
    if is_num(po) and float(po) > alpha and is_num(n) and is_num(fr):
        small = min(float(fr), 1 - float(fr)) * float(n)
        if small < 50:
            out.append(
                f"With about {fmt_int(round(small))} samples in the smaller group, read this as "
                '"no difference shown", not as "no difference": moderate shifts are often missed at '
                "this size (see the validation notes in the documentation)."
            )
    if s.get("dispersion_warning") and is_num(s.get("dispersion_ratio_case_vs_control")):
        out.append(
            f"Caution: the spread of profiles differs between the groups (cases are "
            f"{fmt_num(s['dispersion_ratio_case_vs_control'])} times as dispersed as controls, "
            f"{fmt_share(s.get('case_fraction'))} cases). The omnibus test then also reacts to the "
            "difference in spread, and branch-level tests of mean change are only approximately "
            "calibrated (they can be optimistic for skewed, zero-rich taxa), so treat borderline "
            "branches with care."
        )
    kr, cf = s.get("kr_norm"), s.get("kr_norm_crossfit")
    if is_num(kr):
        txt = (
            f"The size of the shift (the amount of relative abundance that must be moved along the tree, "
            f"i.e. the weighted-UniFrac / Kantorovich–Rubinstein norm{per}) is {fmt_num(kr)}"
        )
        if is_num(cf):
            txt += f"; the out-of-sample (cross-fitted) estimate is {fmt_num(cf)}"
            if float(cf) <= 0:
                txt += ", i.e. the shift does not replicate between random halves of the samples"
        out.append(txt + ".")
    n_sig = s.get("n_edges_q05")
    n_edges = len(edges) if edges is not None else None
    tb = s.get("n_taxa_treebh")
    if is_num(n_sig) and int(n_sig) > 0:
        of = f" of {fmt_int(n_edges)}" if n_edges else ""
        out.append(
            f"{fmt_int(n_sig)}{of} branches of the tree changed at a false discovery rate of {fmt_share(fdr)} "
            f"(Benjamini–Hochberg), and TreeBH selected {_plural(tb, 'named taxon', 'named taxa')}."
        )
    else:
        msg = f"No individual branch passed the {fmt_share(fdr)} false-discovery threshold"
        if is_num(_p_overall(s)) and float(_p_overall(s)) <= alpha:
            msg += (
                ", so the overall shift is spread thinly across many clades rather than concentrated in "
                "specific ones"
            )
        out.append(msg + ".")
    top = _sig_edges(edges, fdr)
    if len(top):
        r = top.iloc[0]
        sign = 1 if float(r["flow"]) > 0 else -1
        out.append(
            f"The largest shift: {readable(r)} has {_rel(sign, ctx)} "
            f"({fmt_pp(r['flow'], unit=' percentage points')}{per}, q = {fmt_p(r['q_bh'])})."
        )
        rest = top.iloc[1:n_top]
        if len(rest):
            items = [
                f"{readable(x)} ({'higher' if float(x['flow']) > 0 else 'lower'}, "
                f"{fmt_pp(x['flow'])}{per}, q = {fmt_p(x['q_bh'])})"
                for _, x in rest.iterrows()
            ]
            out.append("Other leading shifts: " + "; ".join(items) + ".")
    if taxa is not None and len(taxa) and "treebh_selected" in taxa:
        sel = taxa[taxa["treebh_selected"].astype(bool)].copy()
        if len(sel):
            sel = most_specific(sel).head(n_taxa)
            items = [
                f"{strip_rank(t['taxon'])} ({t['rank']}, "
                f"{'higher' if float(t['net_mass_change']) > 0 else 'lower'}, p = {fmt_p(t['p'])})"
                for _, t in sel.iterrows()
                if is_num(t.get("net_mass_change"))
            ]
            if items:
                out.append(
                    "The most specific taxa selected by TreeBH (hierarchical FDR over the GTDB ranks) are: "
                    + "; ".join(items)
                    + "."
                )
    out += technical_sentences(edges, taxa, fdr)
    out += rank_sentences(s, edges, fdr, ctx)
    out += effect_sentences(s, edges, fdr, ctx)
    if modules is not None and len(modules):
        items, any_sig = [], False
        for _, m in modules.iterrows():
            p = m.get("p")
            any_sig |= is_num(p) and float(p) <= alpha
            pr = m.get("p_rank")
            rank_txt = f"; rank test p = {fmt_p(pr)}" if is_num(pr) else ""
            any_sig |= is_num(pr) and float(pr) <= alpha
            items.append(
                f"{str(m['module']).replace('_', ' ')} {fmt_pp(m['net_influx'])}{per} "
                f"(p = {fmt_p(p)}{rank_txt})"
            )
        head = (
            "Predefined taxon modules (net change of the module's relative abundance): "
            if any_sig
            else f"None of the predefined taxon modules changed clearly (all p > {alpha:g}): "
        )
        out.append(head + "; ".join(items) + ".")
    coh = s.get("coherence")
    if is_num(coh):
        txt = (
            f"{fmt_share(coh)} of the shift sits on internal branches, i.e. on whole clades moving together "
            "rather than on single taxa"
        )
        ratio, pc = s.get("coherence_ratio_N2"), s.get("coherence_p_N2")
        pcal, noise = s.get("coherence_p_calibrated"), s.get("coherence_ratio_noise_median")
        if is_num(pcal):
            # primary test: the arrangement ratio calibrated against the design's own noise (METHODS section 7)
            if is_num(ratio):
                txt += (
                    f"; relative to the same changes randomly re-arranged among taxa of similar abundance, this is "
                    f"{fmt_num(ratio)} times the expected value"
                )
                if is_num(noise):
                    txt += f" (pure sampling noise from this study design gives a median of {fmt_num(noise)})"
            if float(pcal) <= alpha:
                txt += (
                    f". Calibrated against that noise, the pattern is more clade-coherent than chance "
                    f"(p = {fmt_p(pcal)}): related taxa tend to change together"
                )
            else:
                txt += (
                    f". Calibrated against that noise, the pattern is not more clade-coherent than the design's "
                    f"own noise (p = {fmt_p(pcal)})"
                )
            if is_num(pc):
                txt += f"; the uncalibrated arrangement test gives p = {fmt_p(pc)}"
        elif is_num(ratio) and is_num(pc):
            if float(pc) <= alpha and float(ratio) > 1:
                txt += (
                    f"; this is {fmt_num(ratio)} times the value expected when the same taxon-level changes are "
                    f"randomly re-arranged among taxa of similar abundance (p = {fmt_p(pc)}), so related taxa "
                    "tend to change together"
                )
            else:
                txt += (
                    f"; this is not more than expected when the same changes are randomly re-arranged among "
                    f"taxa of similar abundance (ratio {fmt_num(ratio)}, p = {fmt_p(pc)})"
                )
        out.append(txt + ".")
    depth = s.get("depth_profile") or {}
    vals = {k: float(depth[k]) for k in DEPTH_ORDER if is_num(depth.get(k))}
    if vals and max(vals.values()) > 0:
        k = max(vals, key=vals.get)
        out.append(
            f"The largest share of the shift ({fmt_share(vals[k])}) is carried by {DEPTH_WORDS[k]}."
        )
    conc, tau, gini = s.get("concentration"), s.get("concentration_tau"), s.get("gini")
    if is_num(conc) and is_num(tau):
        txt = (
            f"The most-shifted clades that together contain {fmt_share(tau)} of the tree's tips account for "
            f"{fmt_share(conc)} of the shift"
        )
        if is_num(gini):
            txt += (
                f" (concentration index {fmt_num(gini, 2)}: 0 when the shift is spread over the tree in "
                "proportion to its tips, approaching 1 when it sits in a few small clades)"
            )
        out.append(txt + ".")
    covs = s.get("covariates") or (ctx.covariates if ctx else [])
    design = "Samples were compared only within their own stratum and the results pooled"
    if covs:
        design += f"; adjusted for {', '.join(str(c) for c in covs)} (Freedman–Lane permutation)."
    else:
        design += (
            "; no covariates were adjusted for, so differences between groups in, e.g., medication, diet, "
            "stool consistency or microbial load may contribute."
        )
    out.append(design)
    dropped = s.get("dropped_strata") or []
    if dropped:
        out.append(
            f"{_plural(len(dropped), 'stratum', 'strata')} could not be used (e.g. no cases or no controls): "
            + ", ".join(str(d) for d in dropped[:10])
            + (" …" if len(dropped) > 10 else "")
            + "."
        )
    return out


def _p_overall(s: dict):
    """The decision p-value: the combined (mean + rank) omnibus when available, else the mean omnibus."""
    return (
        s.get("p_omnibus_combined") if is_num(s.get("p_omnibus_combined")) else s.get("p_omnibus")
    )


def technical_sentences(
    edges: pd.DataFrame | None, taxa: pd.DataFrame | None, fdr: float, n_max: int = 3
) -> list[str]:
    """Flag reported lineages that are rare and differ mainly in presence (batch or contamination)."""
    if edges is None or "possible_technical" not in edges:
        return []
    rows = []
    sig = edges[(edges["q_bh"] <= fdr) & edges["possible_technical"].astype(bool)]
    for _, r in sig.iterrows():
        if not str(r["clade"]).startswith("~"):
            rows.append(
                (str(r["clade"]), r["prevalence_case"], r["prevalence_control"], r["mean_mass"])
            )
    if taxa is not None and "possible_technical" in taxa:
        sel = taxa[taxa["treebh_selected"].astype(bool) & taxa["possible_technical"].astype(bool)]
        for _, t in sel.iterrows():
            rows.append(
                (str(t["taxon"]), t["prevalence_case"], t["prevalence_control"], t["mean_mass"])
            )
    seen, items = set(), []
    for name, p1, p0, m in rows:
        if name in seen:
            continue
        seen.add(name)
        items.append(
            f"{strip_rank(name)} (present in {fmt_share(p1)} of cases and {fmt_share(p0)} of controls, "
            f"mean relative abundance {fmt_share(m)})"
        )
    if not items:
        return []
    more = f" and {len(items) - n_max} more" if len(items) > n_max else ""
    return [
        (
            "Possible technical signal: "
            + "; ".join(items[:n_max])
            + more
            + ". These lineages are rare and "
            "differ mainly in whether they are present at all. That can be biological, but it is also the "
            "typical signature of processing batches and reagent contamination; check that cases and controls "
            "were sampled, extracted and sequenced together before interpreting them."
        )
    ]


def rank_sentences(
    s: dict, edges: pd.DataFrame | None, fdr: float, ctx: ContrastContext | None, n_max: int = 4
) -> list[str]:
    """Compare the mean (flow) tests with the typical-sample (studentised stratified rank) tests."""
    if not s.get("rank_test") or edges is None or "q_rank" not in edges:
        note = s.get("rank_test_note")
        return (
            [f"Typical-sample check (stratified rank test): {note}."]
            if note and not s.get("rank_test")
            else []
        )
    out = [
        f"Typical-sample check (studentised stratified rank test, {s.get('rank_test_note') or 'within strata'}): "
        f"{fmt_int(s.get('n_edges_q05_rank'))} "
        f"branches differ at a false discovery rate of {fmt_share(fdr)}, against {fmt_int(s.get('n_edges_q05'))} "
        "for the test of mean change."
    ]
    named = edges[~edges["clade"].astype(str).str.startswith("~")]
    if "possible_technical" in named:
        named = named[~named["possible_technical"].astype(bool)]
    order = ["q_rank", "mean_mass"] if "mean_mass" in named else ["q_rank"]
    asc = [True, False][: len(order)]
    only_rank = (
        named[(named["q_rank"] <= fdr) & ~(named["q_bh"] <= fdr)]
        .sort_values(order, ascending=asc)
        .head(n_max)
    )
    if len(only_rank):
        case = "/".join(str(v) for v in ctx.case_values) if ctx and ctx.case_values else "case"
        items = [
            f"{readable(r)} ({'higher' if float(r['z_rank']) > 0 else 'lower'} in most {case} samples than "
            f"in controls of the same stratum, q = {fmt_p(r['q_rank'])})"
            for _, r in only_rank.iterrows()
        ]
        out.append(
            "Shifts seen in typical samples but not in the means: "
            + "; ".join(items)
            + ". Here most "
            "samples move one way while a few samples with very large amounts hide the change in the "
            "group means."
        )
    only_mean = (
        named[(named["q_bh"] <= fdr) & ~(named["q_rank"] <= fdr)].sort_values("q_bh").head(n_max)
    )
    if len(only_mean):
        items = [
            f"{readable(r)} (q = {fmt_p(r['q_bh'])}, rank test q = {fmt_p(r['q_rank'])})"
            for _, r in only_mean.iterrows()
        ]
        out.append(
            "Shifts in the means that typical samples do not show: "
            + "; ".join(items)
            + ". These are "
            "carried by a subset of samples with large changes."
        )
    return out


def effect_sentences(
    s: dict, edges: pd.DataFrame | None, fdr: float, ctx: ContrastContext | None
) -> list[str]:
    """Effect sizes with intervals and what the design could detect (METHODS 4.7)."""
    out: list[str] = []
    alpha = ctx.alpha if ctx else 0.05
    level = fmt_share(1 - alpha)
    per = ctx.per_unit if ctx else ""
    if edges is not None and "ci_low" in edges and "tested" in edges:
        named = edges[
            edges["tested"].astype(bool) & ~edges["clade"].astype(str).str.startswith("~")
        ]
        named = named[np.isfinite(pd.to_numeric(named["t"], errors="coerce"))]
        top = named.reindex(named["t"].abs().sort_values(ascending=False).index).head(3)
        if len(top):
            items = [
                f"{readable(r)} {fmt_pp(r['flow'])}{per} ({level} CI {fmt_pp(r['ci_low'])} to "
                f"{fmt_pp(r['ci_high'])}{'' if float(r['q_bh']) <= fdr else '; not significant after FDR'})"
                for _, r in top.iterrows()
            ]
            out.append(
                "Largest estimated changes, whatever their significance: "
                + "; ".join(items)
                + ". These are estimates with their uncertainty, not discoveries: an interval that "
                "includes 0 means the direction is not established."
            )
    pw = s.get("power") or {}
    if is_num(pw.get("median_relative_mde_genus")):
        rel = float(pw["median_relative_mde_genus"])
        disc = pw.get("discovery_factor")
        txt = (
            f"What this study could detect: for a typical genus (median over {fmt_int(pw.get('n_genera'))} "
            f"genera with at least 0.1% abundance in controls), a change of about {fmt_share(rel)} of its "
            f"control abundance (a {fmt_num(1 + rel)}-fold rise) is detected with {fmt_share(pw.get('power'))} "
            f"power when the genus is named in advance (level {alpha:g})"
        )
        if is_num(disc):
            txt += (
                f"; to be picked out among all {fmt_int(pw.get('branches_tested'))} tested branches it needs "
                f"about {fmt_num(disc)} times that"
            )
        txt += (
            ". Twice as many samples (same case fraction) lower these limits by a factor of 0.71, four "
            "times as many by 0.5"
        )
        f2 = pw.get("sample_size_factor_for_doubling")
        if is_num(f2) and float(f2) > 1:
            txt += (
                f"; detecting a doubling of a typical genus would need about {fmt_num(f2)} times the "
                "present number of samples"
            )
        out.append(txt + " (normal approximation; a planning guide, not a guarantee).")
    return out


# ------------------------------------------------------------------ several contrasts
def consensus_contrasts(summary_json: dict) -> tuple[list[str], list[str]]:
    """(contrasts entering the consensus / nosology, contrasts left out); older runs used all contrasts."""
    s = summary_json or {}
    allc = list(s.get("contrasts") or {})
    nos = s.get("nosology") or {}
    if isinstance(nos.get("consensus_contrasts"), list):
        inc = [str(x) for x in nos["consensus_contrasts"]]
        exc = [
            str(x)
            for x in (nos.get("excluded_from_consensus") or [c for c in allc if c not in inc])
        ]
        return inc, exc
    return allc, []


def shared_summary(
    summary_json: dict,
    shared_edges: pd.DataFrame | None = None,
    *,
    distances: pd.DataFrame | None = None,
    fdr: float = 0.05,
    n_top: int = 3,
) -> list[str]:
    """What the contrasts have in common (needs >= 2 contrasts)."""
    s = summary_json or {}
    names, excluded = consensus_contrasts(s)
    D = len(names)
    if D < 2:
        if excluded and len(s.get("contrasts") or {}) >= 2:
            return [
                "Shared structure is only computed between case-control (or paired) contrasts, which compare "
                f"the same kind of quantity; {', '.join(excluded)} "
                f"{'is a per-unit trend' if len(excluded) == 1 else 'are per-unit trends'}, and fewer than two "
                "case-control contrasts remain."
            ]
        return []
    lp = s.get("consensus_lp") or {}
    core = s.get("consensus_core") or {}
    out = [
        "“Shared” means the part of each contrast's shift that the contrasts have in common: the same "
        "clades moving in the same direction. It is measured on the tree, so a shift in a genus and a shift in "
        "a sister genus count as partly shared."
    ]
    if excluded:
        out.append(
            f"Compared contrasts: {', '.join(names)}. Left out: {', '.join(excluded)} (continuous or "
            "ordinal contrasts are per-unit trends, not group differences, so they are not on the same scale)."
        )
    S_lp, S_core = lp.get("shared_fraction"), core.get("shared_fraction")
    if is_num(S_lp):
        level = (
            "mostly a common signature"
            if float(S_lp) >= 0.5
            else "partly shared"
            if float(S_lp) >= 0.2
            else "largely specific to each contrast"
        )
        txt = (
            f"About {fmt_share(S_lp)} of the total shift is shared across the {D} contrasts "
            f"(consensus by the Kantorovich–Rubinstein median), i.e. the shifts are {level}"
        )
        if is_num(S_core):
            txt += (
                f"; the strict core, made of clades that move in the same direction in every contrast, "
                f"accounts for {fmt_share(S_core)}"
            )
        out.append(txt + ".")
    if shared_edges is not None and len(shared_edges) and "q_pc" in shared_edges:
        q = pd.to_numeric(shared_edges["q_pc"], errors="coerce")
        u = (
            int(shared_edges["pc_u"].iloc[0])
            if "pc_u" in shared_edges and is_num(shared_edges["pc_u"].iloc[0])
            else None
        )
        k = int((q <= fdr).sum())
        need = f"at least {u} of the {D}" if u else "several"
        out.append(
            f"{_plural(k, 'branch', 'branches')} move in a consistent direction in {need} contrasts "
            f"(directional partial-conjunction test, FDR {fmt_share(fdr)})."
        )
        if k and "p_pc_directional" in shared_edges:
            top = shared_edges[q <= fdr].sort_values("p_pc_directional", kind="stable").head(n_top)
            items = [
                f"{readable(r)} ({'higher' if int(r['direction']) > 0 else 'lower'}, "
                f"q = {fmt_p(r['q_pc'])})"
                for _, r in top.iterrows()
            ]
            out.append(
                "Most consistent shared shifts: "
                + "; ".join(items)
                + " (higher = higher relative abundance "
                "in cases, or with increasing value for continuous contrasts)."
            )
    if distances is not None and len(distances) >= 2:
        best = None
        cols = list(distances.columns)
        for i, a in enumerate(cols):
            for b in cols[i + 1 :]:
                d = distances.loc[a, b] if a in distances.index else None
                if is_num(d) and (best is None or float(d) < best[2]):
                    best = (a, b, float(d))
        if best:
            out.append(
                f"The two contrasts that reshape the tree most similarly are “{best[0]}” and "
                f"“{best[1]}” (flow distance {fmt_num(best[2])})."
            )
    return out


# ------------------------------------------------------------------ caveats
def caveats(summary_json: dict | None = None, manifest: dict | None = None) -> list[str]:
    """General limitations that apply to every MicroFlow run."""
    covs = sorted(
        {
            str(c)
            for c in ((summary_json or {}).get("contrasts") or {}).values()
            for c in (c.get("covariates") or [])
        }
    )
    adj = (
        f"Only the listed covariates ({', '.join(covs)}) were adjusted for; other factors"
        if covs
        else "No covariates were adjusted for; factors"
    )
    return [
        "Relative, not absolute: profiles are compositions (they sum to 100%), so a clade with “higher relative "
        "abundance” may have grown, or other clades may have shrunk. Without microbial-load measurements the two "
        "cannot be told apart.",
        "Association, not causation: these are observational comparisons. They show which lineages differ between "
        "groups, not whether the microbes cause, follow from, or merely accompany the condition.",
        "Study-stratified design: samples are only compared within their own study (or batch / subject) and the "
        "within-study contrasts are pooled, which removes between-study differences in sequencing and "
        "profiling but also means the results describe the average within-study difference.",
        f"{adj} such as medication (e.g. proton-pump inhibitors, antibiotics, metformin), diet, stool consistency "
        "or microbial load may differ between groups and could contribute to the shifts.",
        "Taxa that could not be placed on the reference tree are excluded and the remaining abundances re-scaled; "
        "check the placed fraction in “Data & quality”.",
        "Branch-level results depend on the reference tree (GTDB) and its taxonomy; names such as “part of X” "
        "denote clades that contain only some members of taxon X on the analysis tree.",
    ]
