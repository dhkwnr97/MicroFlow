"""Self-contained HTML report (one file, works offline) and a Markdown summary for chat tools.

``render_report(run_dir)`` reads only the run folder written by
:func:`microflow.results.save_run`; every number shown comes from those files.
"""

from __future__ import annotations

import base64
import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from microflow.report import narrative as N
from microflow.report.common import (
    ContrastContext,
    as_run,
    contrast_context,
    fmt_int,
    fmt_num,
    fmt_p,
    fmt_pp,
    fmt_share,
    is_num,
    pp_value,
    readable,
    run_clade_descriptions,
    strip_rank,
    with_readable,
)
from microflow.results import RunResult
from microflow.version import __version__

__all__ = ["render_report", "render_markdown_summary", "top_clades_table", "METHODS_TEXT"]

TEMPLATES = Path(__file__).with_name("templates")
SUPPORTED_LANGS = ("en",)

METHODS_TEXT = [
    (
        "Placement on the GTDB tree",
        "Each profiled taxon is mapped to the Genome Taxonomy Database (GTDB) and the reference tree is pruned to "
        "the taxa present. Taxa resolved only to a higher rank are attached as pseudo-tips at that rank's node. "
        "Each sample is re-scaled to sum to 100% over the placed taxa.",
    ),
    (
        "Phylogenetic transport flows",
        "For every branch of the tree, the flow is the difference in the summed relative abundance of all taxa below "
        "that branch, estimated within each study and pooled (study fixed effects; with a continuous variable, the "
        "change per unit). Weighted by branch length, the flows add up exactly to the weighted-UniFrac "
        "(tree-Wasserstein, Kantorovich–Rubinstein) distance between the groups, so each branch's share of that "
        "distance (its “transport”) is known exactly. The per-branch flow is unique even though the full "
        "optimal transport plan is not.",
    ),
    (
        "Statistical tests",
        "Labels are permuted only within each study (or subject for paired designs), so between-study differences "
        "cannot create signal. Covariates are handled with the Freedman–Lane scheme (permuting residuals). "
        "Monte-Carlo p-values are (b + 1)/(B + 1); for very small p-values the permutation tail is extrapolated with a "
        "generalized Pareto distribution (GPD), conservatively. Branch p-values are controlled with the "
        "Benjamini–Hochberg false discovery rate (FDR); named taxa (phylum to species) with TreeBH, a hierarchical "
        "FDR procedure that tests the GTDB ranks top-down. The omnibus test uses the total size of the shift.",
    ),
    (
        "Size and architecture of the shift",
        "The size of the shift is reported raw and cross-fitted (estimated on one random half of each study and "
        "checked on the other), which removes the upward bias of noise. Coherence is the share of the shift on "
        "internal branches (clades moving together). Its ratio to an arrangement null (the same taxon-level "
        "changes shuffled among taxa of similar baseline abundance and prevalence) is then calibrated against the "
        "same ratio computed for pure noise flows from within-study label permutations; this design-calibrated "
        "p-value is the primary coherence test, because related taxa co-vary and even noise looks clustered on the "
        "tree (the uncalibrated arrangement p-value is shown as secondary). The depth profile splits "
        "the shift by the deepest rank shared by all members of each branch; concentration is the share of the "
        "shift captured by the most-shifted clades holding a fixed fraction of the tips (phylogenetic Lorenz curve, "
        "Gini).",
    ),
    (
        "Several contrasts",
        "Shared structure is the Kantorovich–Rubinstein median of the contrasts' flows (a linear program that "
        "respects mass conservation); the strict core keeps only branches that move in the same direction in every "
        "contrast. Directional partial-conjunction tests ask whether a branch moves the same way in at least u "
        "contrasts. Distances between flows give a map of the contrasts (principal coordinates).",
    ),
]


# ------------------------------------------------------------------ cells and tables
def _cell(text: Any, sort: Any = None, cls: str = "", title: str = "") -> dict:
    if sort is None or (isinstance(sort, float) and not is_num(sort)):
        sort = "" if not isinstance(text, str) else text
    elif is_num(sort) and not cls:
        cls = "num"
    return {"text": str(text), "sort": sort, "cls": cls, "title": title}


def _dir_cell(sign: float, ctx: ContrastContext | None, words: str | None = None) -> dict:
    if not is_num(sign) or float(sign) == 0:
        return _cell("no change", 0)
    up = float(sign) > 0
    w = words or (ctx.up if (ctx and up) else ctx.down if ctx else ("higher" if up else "lower"))
    return _cell(("▲ " if up else "▼ ") + w, 1 if up else -1, "up" if up else "down")


def top_clades_table(
    edges: pd.DataFrame, ctx: ContrastContext, n: int | None = 50
) -> tuple[list, int]:
    """Rows for the top significant clades (top_clade & q_bh <= FDR, by kr_contribution)."""
    q = pd.to_numeric(edges["q_bh"], errors="coerce")
    m = q <= ctx.fdr
    if "top_clade" in edges:
        m &= edges["top_clade"].astype(bool)
    sig = edges[m].sort_values("kr_contribution", ascending=False, kind="stable")
    total = len(sig)
    if n is not None:
        sig = sig.head(n)
    rows = []
    for _, r in sig.iterrows():
        rows.append(
            [
                _cell(readable(r), title=str(r["clade"])),
                _dir_cell(r["flow"], ctx),
                _cell(fmt_pp(r["flow"]) + ctx.per_unit, pp_value(r["flow"])),
                _cell(fmt_p(r["q_bh"]), r["q_bh"]),
                _cell(fmt_int(r["n_tips"]), r["n_tips"]),
                _cell(fmt_num(r["kr_contribution"]), r["kr_contribution"]),
            ]
        )
    return rows, total


def _treebh_table(taxa: pd.DataFrame, ctx: ContrastContext) -> list:
    if taxa is None or not len(taxa) or "treebh_selected" not in taxa:
        return []
    sel = N.most_specific(taxa[taxa["treebh_selected"].astype(bool)])
    rows = []
    for _, t in sel.iterrows():
        rows.append(
            [
                _cell(strip_rank(t["taxon"]), title=str(t["taxon"])),
                _cell(t["rank"]),
                _dir_cell(t["net_mass_change"], ctx),
                _cell(fmt_pp(t["net_mass_change"]) + ctx.per_unit, pp_value(t["net_mass_change"])),
                _cell(fmt_int(t["n_tips"]), t["n_tips"]),
                _cell(fmt_p(t["p"]), t["p"]),
            ]
        )
    return rows


def _modules_table(modules: pd.DataFrame, ctx: ContrastContext, spec_modules: dict) -> list:
    rows = []
    if modules is None:
        return rows
    for _, m in modules.iterrows():
        genera = spec_modules.get(str(m["module"]), [])
        rows.append(
            [
                _cell(str(m["module"]).replace("_", " ")),
                _cell(", ".join(genera) if genera else "n/a"),
                _cell(fmt_int(m["n_tips"]), m["n_tips"]),
                _dir_cell(m["net_influx"], ctx)
                if is_num(m.get("p")) and float(m["p"]) <= ctx.alpha
                else _cell("not significant", 0),
                _cell(fmt_pp(m["net_influx"]) + ctx.per_unit, pp_value(m["net_influx"])),
                _cell(
                    f"{fmt_pp(m['ci_low'])} to {fmt_pp(m['ci_high'])}"
                    if is_num(m.get("ci_low"))
                    else "n/a",
                    m.get("ci_low"),
                ),
                _cell(fmt_num(m.get("internal_kr")), m.get("internal_kr")),
                _cell(fmt_p(m.get("p")), m.get("p")),
            ]
        )
    return rows


def _effects_table(edges: pd.DataFrame, ctx: ContrastContext, n: int = 15) -> list:
    """Largest estimated changes among named, tested branches, with intervals (estimates, not tests)."""
    if edges is None or "ci_low" not in edges or "tested" not in edges:
        return []
    e = edges[edges["tested"].astype(bool) & ~edges["clade"].astype(str).str.startswith("~")]
    t = pd.to_numeric(e["t"], errors="coerce")
    e = e[np.isfinite(t)].reindex(t.abs().sort_values(ascending=False).index).head(n)
    rows = []
    for _, r in e.iterrows():
        sig = is_num(r.get("q_bh")) and float(r["q_bh"]) <= ctx.fdr
        rel = r.get("rel_effect_rank")
        rows.append(
            [
                _cell(readable(r), title=str(r["clade"])),
                _cell(fmt_pp(r["flow"]) + ctx.per_unit, pp_value(r["flow"])),
                _cell(f"{fmt_pp(r['ci_low'])} to {fmt_pp(r['ci_high'])}", r["ci_low"]),
                _cell(fmt_p(r["q_bh"]), r["q_bh"]),
                _cell(fmt_share(rel) if is_num(rel) else "n/a", rel),
                _cell("finding" if sig else "estimate only", int(sig), "up" if sig else ""),
            ]
        )
    return rows


def _strata_table(strata: pd.DataFrame, ctx: ContrastContext) -> list:
    rows = []
    for _, s in strata.iterrows():
        nc = s.get("n_case")
        rows.append(
            [
                _cell(s["stratum"]),
                _cell(fmt_int(s["n"]), s["n"]),
                _cell(fmt_int(nc) if is_num(nc) else "n/a", nc if is_num(nc) else None),
                _cell(
                    fmt_int(float(s["n"]) - float(nc)) if is_num(nc) else "n/a",
                    float(s["n"]) - float(nc) if is_num(nc) else None,
                ),
                _cell(str(s.get("covariates_used") or "none")),
            ]
        )
    return rows


def _shared_table(shared: pd.DataFrame, D: int, fdr: float, n: int = 20) -> tuple[list, int]:
    if shared is None or "p_pc_directional" not in shared:
        return [], 0
    s = shared.sort_values("p_pc_directional", kind="stable")
    q = pd.to_numeric(s["q_pc"], errors="coerce")
    n_sig = int((q <= fdr).sum())
    u = int(s["pc_u"].iloc[0]) if "pc_u" in s and len(s) else None
    rows = []
    for _, r in s.head(n).iterrows():
        d = int(r["direction"]) if is_num(r.get("direction")) else 0
        words = f"{'higher' if d > 0 else 'lower'} in ≥ {u} of {D} contrasts" if u else None
        rows.append(
            [
                _cell(readable(r), title=str(r["clade"])),
                _dir_cell(d, None, words),
                _cell(fmt_p(r["p_pc_directional"]), r["p_pc_directional"]),
                _cell(fmt_p(r["q_pc"]), r["q_pc"]),
                _cell(fmt_pp(r.get("g_lp")), pp_value(r.get("g_lp"))),
            ]
        )
    return rows, n_sig


def _png_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _cards(s: dict, ctx: ContrastContext, n_edges: int) -> list[dict]:
    return [
        {
            "label": "Samples",
            "value": fmt_int(s.get("n_samples")),
            "hint": f"in {fmt_int(s.get('n_strata'))} strata",
        },
        {
            "label": "Overall shift",
            "value": f"p = {fmt_p(s.get('p_omnibus_combined') if s.get('p_omnibus_combined') is not None else s.get('p_omnibus'))}",
            "hint": (
                f"mean p = {fmt_p(s.get('p_omnibus'))}, typical-sample p = {fmt_p(s.get('p_omnibus_rank'))} "
                f"(combined: 2 x the smaller; {fmt_int(s.get('permutations'))} permutations)"
                if s.get("p_omnibus_rank") is not None
                else f"omnibus permutation test ({fmt_int(s.get('permutations'))} permutations)"
            ),
        },
        {
            "label": "Typical-sample branches",
            "value": fmt_int(s.get("n_edges_q05_rank")) if s.get("rank_test") else "–",
            "hint": "studentised stratified rank test, FDR"
            if s.get("rank_test")
            else "not computed (see text)",
        },
        {
            "label": "Branches changed",
            "value": fmt_int(s.get("n_edges_q05")),
            "hint": f"of {fmt_int(n_edges)} at FDR {fmt_share(ctx.fdr)}",
        },
        {
            "label": "Named taxa (TreeBH)",
            "value": fmt_int(s.get("n_taxa_treebh")),
            "hint": "hierarchical FDR",
        },
        {
            "label": "Size of shift",
            "value": fmt_num(s.get("kr_norm")),
            "hint": f"cross-fitted: {fmt_num(s.get('kr_norm_crossfit'))}{ctx.per_unit}",
        },
        {
            "label": "Coherence",
            "value": fmt_share(s.get("coherence")),
            "hint": (
                f"on internal branches; calibrated p = {fmt_p(s.get('coherence_p_calibrated'))} "
                f"(arrangement-null p = {fmt_p(s.get('coherence_p_N2'))})"
                if is_num(s.get("coherence_p_calibrated"))
                else f"on internal branches; null ratio {fmt_num(s.get('coherence_ratio_N2'))}, "
                f"p = {fmt_p(s.get('coherence_p_N2'))}"
            ),
        },
    ]


# ------------------------------------------------------------------ main entry
def render_report(
    run_dir: str | Path,
    out: str | Path | None = None,
    *,
    lang: str = "en",
    collapse_rank: str | None = "genus",
    max_labels: int = 25,
    top_n: int = 50,
) -> Path:
    """Render ONE self-contained HTML report for a run folder (default ``<run_dir>/report.html``).

    Static tree figures are also written as PNG (200 dpi) and SVG to ``<run_dir>/figures/`` (or, when ``out`` is
    outside the run folder, to ``<out stem>_figures/`` next to the report, leaving the run folder untouched).
    """
    from microflow.viz import plots
    from microflow.viz.interactive import (
        nosology_html,
        plotly_bundle_script,
        taxonomy_sunburst_html,
    )
    from microflow.viz.tree_static import tree_flow_figure

    if lang not in SUPPORTED_LANGS:
        warnings.warn(
            f"language {lang!r} is not available yet; writing the report in English", stacklevel=2
        )
        lang = "en"
    run = as_run(run_dir)
    rd = run.run_dir
    out = Path(out) if out else rd / "report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    # figures go to <run_dir>/figures for the default report, else next to the report (run folder untouched)
    inside = out.resolve().parent == rd.resolve()
    fig_dir = rd / "figures" if inside else out.parent / f"{out.stem}_figures"
    try:
        fig_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        fig_dir = out.parent / f"{out.stem}_figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
    S, M = run.summary, run.manifest
    spec = M.get("spec") or {}
    desc = run_clade_descriptions(run)
    contrasts = []
    for name in run.contrast_names:
        s = S["contrasts"][name]
        ctx = contrast_context(M, S, name)
        edges, taxa = with_readable(run.table(name, "edges"), desc), run.table(name, "taxa")
        modules, strata = run.table(name, "modules"), run.table(name, "strata")
        fig = tree_flow_figure(run, name, collapse_rank=collapse_rank, max_labels=max_labels)
        png, svg = fig_dir / f"tree_{ctx.slug}.png", fig_dir / f"tree_{ctx.slug}.svg"
        fig.savefig(png, dpi=200, facecolor="white")
        fig.savefig(svg, facecolor="white")
        tree_b64 = plots.fig_to_base64(fig, dpi=100)
        top_rows, n_top = top_clades_table(edges, ctx, top_n)
        contrasts.append(
            {
                "name": name,
                "slug": ctx.slug,
                "kind": ctx.kind,
                "groups": ctx.groups_text,
                "stratum": ctx.stratum or "none (one group)",
                "up": ctx.up,
                "down": ctx.down,
                "cards": _cards(s, ctx, len(edges)),
                "narrative": N.contrast_summary(s, edges, taxa, ctx=ctx, modules=modules),
                "tree_png": tree_b64,
                "tree_files": [os.path.relpath(png, out.parent), os.path.relpath(svg, out.parent)],
                "sunburst": taxonomy_sunburst_html(run, name, include_plotlyjs=False),
                "top_rows": top_rows,
                "n_top": n_top,
                "top_n": top_n,
                "treebh_rows": _treebh_table(taxa, ctx),
                "module_rows": _modules_table(modules, ctx, spec.get("modules") or {}),
                "allocation": s.get("allocation", []),
                "unstable": [
                    str(v)
                    for v in taxa.loc[
                        (taxa["allocation_low"] < -1e-12) & (taxa["allocation_high"] > 1e-12),
                        "taxon",
                    ]
                ]
                if "allocation_low" in taxa
                else [],
                "scale": s.get("prediction_scale"),
                "raw_loss": s.get("loso_kr_raw"),
                "half_loss": s.get("loso_kr_half"),
                "prediction_status": s.get("prediction_status"),
                "effect_rows": _effects_table(edges, ctx),
                "ci_level": fmt_share(1 - ctx.alpha),
                "modules_png": plots.module_influx_png(modules, ctx) if len(modules) else None,
                "depth_png": plots.depth_profile_png(s.get("depth_profile") or {}),
                "volcano_png": plots.volcano_png(edges, ctx),
                "strata_rows": _strata_table(strata, ctx),
                "strata_png": plots.strata_png(strata, ctx),
                "dropped": s.get("dropped_strata") or [],
                "per_unit": ctx.per_unit,
                "fdr": fmt_share(ctx.fdr),
            }
        )
    shared = None
    shared_edges = with_readable(run.optional("shared_edges"), desc)
    cons_names, cons_excluded = N.consensus_contrasts(S)
    if len(cons_names) >= 2:
        fdr = float(spec.get("fdr") or spec.get("alpha") or 0.05)
        rows, n_sig = _shared_table(shared_edges, len(cons_names), fdr)
        lp, core = S.get("consensus_lp") or {}, S.get("consensus_core") or {}
        shared = {
            "narrative": N.shared_summary(
                S, shared_edges, distances=run.optional("distances"), fdr=fdr
            ),
            "cards": [
                {
                    "label": "Shared fraction",
                    "value": fmt_share(lp.get("shared_fraction")),
                    "hint": "Kantorovich–Rubinstein median consensus",
                },
                {
                    "label": "Strict shared core",
                    "value": fmt_share(core.get("shared_fraction")),
                    "hint": "same direction in every contrast",
                },
                {
                    "label": "Consistent branches",
                    "value": fmt_int(n_sig),
                    "hint": f"partial conjunction, FDR {fmt_share(fdr)}",
                },
            ],
            "rows": rows,
            "n_sig": n_sig,
            "included": cons_names,
            "excluded": cons_excluded,
            "nosology": nosology_html(run, include_plotlyjs=False),
        }
    placement = run.optional("placement")
    place_rows = []
    if placement is not None and len(placement):
        for col in ("method", "resolved_rank"):
            if col in placement:
                vc = placement[col].astype(str).value_counts()
                for k, v in vc.items():
                    k = k if k not in ("", "nan", "None", "<NA>") else "none (not placed)"
                    place_rows.append(
                        [
                            _cell(col.replace("_", " ")),
                            _cell(k),
                            _cell(fmt_int(v), int(v)),
                            _cell(fmt_share(v / len(placement)), float(v / len(placement))),
                        ]
                    )
    quality = [
        {
            "label": "Samples analysed",
            "value": fmt_int(S.get("n_samples_total")),
            "hint": "after placement filter",
        },
        {
            "label": "Tree tips",
            "value": fmt_int(S.get("n_tips")),
            "hint": f"{fmt_int(S.get('n_edges'))} branches",
        },
        {
            "label": "Placed abundance",
            "value": fmt_share(S.get("placed_fraction_median")),
            "hint": f"median per sample; 10th percentile {fmt_share(S.get('placed_fraction_p10'))}",
        },
        {
            "label": "Reference",
            "value": N.reference_name(M.get("reference")),
            "hint": f"min. placed fraction {fmt_share(spec.get('min_placed_fraction'))}",
        },
    ]
    ctx_all = {
        "lang": lang,
        "title": f"MicroFlow report — {rd.name}",
        "version": M.get("microflow_version", __version__),
        "created": M.get("created_utc", ""),
        "overview": N.overview(S, M),
        "quality": quality,
        "place_rows": place_rows,
        "contrasts": contrasts,
        "shared": shared,
        "methods": METHODS_TEXT,
        "limitations": N.caveats(S, M),
        "settings": [
            ("permutations", fmt_int(spec.get("permutations"))),
            ("FDR level", fmt_share(spec.get("fdr"))),
            ("seed", str(spec.get("seed", "n/a"))),
            ("cross-fitting splits", fmt_int(spec.get("crossfit_splits"))),
            ("arrangement-null permutations", fmt_int(spec.get("concentration_permutations"))),
        ],
        "manifest_json": json.dumps(M, indent=2, sort_keys=False, default=str),
        "plotly_js": plotly_bundle_script(),
        "collapse_rank": collapse_rank or "none",
    }
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES)),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    html = env.get_template("report.html.j2").render(**ctx_all)
    out.write_text(html, encoding="utf-8")
    return out


# ------------------------------------------------------------------ markdown
def _md_escape(s: str) -> str:
    return str(s).replace("|", "\\|")


def render_markdown_summary(run_dir: str | Path | RunResult, *, top_n: int = 10) -> str:
    """Compact Markdown summary (overview, key numbers, narrative, top clades, caveats) for chat / MCP."""
    run = as_run(run_dir)
    S, M = run.summary, run.manifest
    lines = [f"# MicroFlow results: {run.run_dir.name}", ""]
    lines += [f"- {x}" for x in N.overview(S, M)]
    desc = run_clade_descriptions(run)
    for name in run.contrast_names:
        s = S["contrasts"][name]
        ctx = contrast_context(M, S, name)
        edges, taxa = with_readable(run.table(name, "edges"), desc), run.table(name, "taxa")
        lines += ["", f"## {name}", ""]
        if ctx.groups_text:
            lines += [f"*{ctx.groups_text}*", ""]
        lines += ["| measure | value |", "|---|---|"]
        for c in _cards(s, ctx, len(edges)):
            lines.append(
                f"| {_md_escape(c['label'])} | {_md_escape(c['value'])} ({_md_escape(c['hint'])}) |"
            )
        lines.append("")
        lines += [
            f"- {x}"
            for x in N.contrast_summary(s, edges, taxa, ctx=ctx, modules=run.table(name, "modules"))
        ]
        rows, total = top_clades_table(edges, ctx, top_n)
        if rows:
            lines += [
                "",
                f"Top significant clades ({len(rows)} of {total}, sorted by share of the shift):",
                "",
                "| clade | direction | change | q | tips |",
                "|---|---|---|---|---|",
            ]
            for r in rows:
                lines.append("| " + " | ".join(_md_escape(c["text"]) for c in r[:5]) + " |")
    if len(run.contrast_names) >= 2:
        sh = N.shared_summary(
            S,
            with_readable(run.optional("shared_edges"), desc),
            distances=run.optional("distances"),
            fdr=float(
                (M.get("spec") or {}).get("fdr") or (M.get("spec") or {}).get("alpha") or 0.05
            ),
        )
        if sh:
            lines += ["", "## Shared across contrasts", ""] + [f"- {x}" for x in sh]
    lines += ["", "## Caveats", ""] + [f"- {x}" for x in N.caveats(S, M)]
    report = run.run_dir / "report.html"
    if report.exists():
        lines += ["", f"Full report: `{report}`"]
    return "\n".join(lines) + "\n"
