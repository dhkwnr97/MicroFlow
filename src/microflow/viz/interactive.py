"""Interactive (plotly) figures for the self-contained HTML report.

All functions return HTML fragments.  ``include_plotlyjs='inline'`` embeds the full
plotly.js bundle in the fragment (offline, self-contained); the report passes ``False`` to
every figure and embeds the bundle exactly once via :func:`plotly_bundle_script`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from microflow.report.common import (
    COLOR_DOWN,
    COLOR_UP,
    RANKS,
    as_run,
    contrast_context,
    fmt_int,
    fmt_p,
    fmt_pp,
    is_num,
    resolve_contrast,
    strip_rank,
)
from microflow.results import RunResult

__all__ = ["taxonomy_sunburst_html", "nosology_html", "plotly_bundle_script", "figure_html"]

DIVERGING = [
    [0.0, COLOR_DOWN],
    [0.25, "#92c5de"],
    [0.5, "#f7f7f7"],
    [0.75, "#f4a582"],
    [1.0, COLOR_UP],
]
_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {"format": "svg", "filename": "microflow_figure"},
}


def _js_mode(include_plotlyjs):
    if include_plotlyjs in ("inline", True):
        return True
    if include_plotlyjs in (None, False, "none", ""):
        return False
    return include_plotlyjs  # e.g. 'cdn' or a path, passed through for advanced users


def figure_html(fig: go.Figure, *, include_plotlyjs="inline", height: str = "560px") -> str:
    return fig.to_html(
        full_html=False,
        include_plotlyjs=_js_mode(include_plotlyjs),
        config=_CONFIG,
        default_height=height,
        default_width="100%",
    )


def plotly_bundle_script() -> str:
    """``<script>`` tag with the full plotly.js bundle (embed once per HTML page)."""
    from plotly.offline import get_plotlyjs

    return f'<script type="text/javascript">{get_plotlyjs()}</script>'


# ------------------------------------------------------------------ sunburst
def sunburst_frame(
    tips: pd.DataFrame, taxa: pd.DataFrame, *, max_rank: str = "genus"
) -> pd.DataFrame:
    """One row per taxon of the analysis tree (domain..max_rank) with tips, net change, p, TreeBH."""
    depth = RANKS.index(max_rank) + 1
    cols = [c for c in RANKS[:depth] if c in tips.columns]
    lin = tips[cols].astype(object).where(tips[cols].notna(), "").astype(str)
    lin = lin.replace({"nan": "", "None": ""})
    rows: dict[str, dict] = {}
    for path in lin.itertuples(index=False):
        parent = ""
        for rk, name in zip(cols, path, strict=True):
            if not name:
                break
            node = f"{parent}|{name}" if parent else name
            r = rows.get(node)
            if r is None:
                rows[node] = {"id": node, "parent": parent, "taxon": name, "rank": rk, "n_tips": 1}
            else:
                r["n_tips"] += 1
            parent = node
    df = pd.DataFrame(list(rows.values()), columns=["id", "parent", "taxon", "rank", "n_tips"])
    if taxa is not None and len(taxa):
        t = taxa.drop_duplicates(["rank", "taxon"]).set_index(["rank", "taxon"])
        key = pd.MultiIndex.from_arrays([df["rank"], df["taxon"]])
        for c in ("net_mass_change", "p", "treebh_selected", "kr_content"):
            df[c] = t[c].reindex(key).to_numpy() if c in t.columns else np.nan
    else:
        for c in ("net_mass_change", "p", "treebh_selected", "kr_content"):
            df[c] = np.nan
    df["tested"] = pd.to_numeric(df["p"], errors="coerce").notna()
    return df


def taxonomy_sunburst_html(
    run: RunResult | str | Path,
    contrast: str,
    include_plotlyjs="inline",
    *,
    max_rank: str = "genus",
    height: str = "640px",
) -> str:
    """Plotly sunburst domain -> phylum -> ... -> genus, coloured by net relative-abundance change.

    Segment size = number of tree tips in the taxon; colour = ``net_mass_change`` of the taxon
    (red = higher in cases, blue = lower; symmetric range); hover shows taxon, tips, net change,
    permutation p and whether TreeBH selected the taxon.
    """
    run = as_run(run)
    name = resolve_contrast(run, contrast)
    ctx = contrast_context(run.manifest, run.summary, name)
    df = sunburst_frame(run.tips, run.table(name, "taxa"), max_rank=max_rank)
    net = pd.to_numeric(df["net_mass_change"], errors="coerce").to_numpy(dtype=float)
    col = np.where(np.isfinite(net), 100.0 * net, 0.0)  # percentage points
    finite = np.abs(100.0 * net[np.isfinite(net)])
    m = float(np.quantile(finite, 0.98)) if finite.size else 0.0
    m = m if m > 0 else (float(finite.max()) if finite.size and finite.max() > 0 else 1e-4)
    net_txt = [fmt_pp(v) + ctx.per_unit if is_num(v) else "not tested" for v in net]
    p_txt = [fmt_p(v) if is_num(v) else "not tested" for v in df["p"]]
    sel = df["treebh_selected"].astype(object)
    sel_txt = [
        "yes" if v is True or v == 1 else ("no" if is_num(df["p"].iloc[i]) else "not tested")
        for i, v in enumerate(sel)
    ]
    custom = np.column_stack(
        [
            df["taxon"].to_numpy(),
            df["rank"].to_numpy(),
            [fmt_int(v) for v in df["n_tips"]],
            net_txt,
            p_txt,
            sel_txt,
        ]
    )
    short = {pid: f"n{i}" for i, pid in enumerate(df["id"])}  # compact ids keep the HTML small
    short[""] = ""
    fig = go.Figure(
        go.Sunburst(
            ids=[short[x] for x in df["id"]],
            parents=[short.get(x, "") for x in df["parent"]],
            labels=[strip_rank(x) for x in df["taxon"]],
            values=df["n_tips"],
            branchvalues="total",
            maxdepth=4,
            insidetextorientation="radial",
            marker=dict(
                colors=col,
                colorscale=DIVERGING,
                cmin=-m,
                cmax=m,
                cmid=0.0,
                line=dict(color="white", width=0.5),
                colorbar=dict(
                    title=dict(text="net change<br>(percentage<br>points)", side="right"),
                    thickness=12,
                ),
            ),
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>tips on the tree: %{customdata[2]}"
                "<br>net change in relative abundance: %{customdata[3]}<br>permutation p: %{customdata[4]}"
                "<br>selected by TreeBH: %{customdata[5]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        margin=dict(t=40, l=10, r=10, b=10),
        title=dict(
            text=f"Taxonomy view: red = {ctx.up}, blue = {ctx.down} (click to zoom)",
            font=dict(size=13),
            x=0.01,
        ),
    )
    return figure_html(fig, include_plotlyjs=include_plotlyjs, height=height)


# ------------------------------------------------------------------ nosology
def nosology_html(run: RunResult | str | Path, include_plotlyjs="inline") -> str:
    """Map of contrasts (PCoA of flow distances, if >= 3 contrasts) plus a distance heatmap."""
    run = as_run(run)
    dist = run.optional("distances")
    pcoa = run.optional("pcoa")
    parts: list[str] = []
    first = True

    def js():
        nonlocal first
        mode = include_plotlyjs if first else False
        first = False
        return mode

    if pcoa is not None and {"PCo1", "PCo2"} <= set(pcoa.columns) and len(pcoa) >= 3:
        expl = (run.summary.get("nosology") or {}).get("pcoa_explained") or []
        ax_lab = [
            f"PCo{i + 1}"
            + (f" ({100 * float(expl[i]):.0f}%)" if i < len(expl) and is_num(expl[i]) else "")
            for i in range(2)
        ]
        fig = go.Figure(
            go.Scatter(
                x=pcoa["PCo1"],
                y=pcoa["PCo2"],
                mode="markers+text",
                text=[str(i) for i in pcoa.index],
                textposition="top center",
                marker=dict(size=13, color="#4d4d4d", line=dict(color="white", width=1)),
                hovertemplate="<b>%{text}</b><extra></extra>",
            )
        )
        fig.update_layout(
            title=dict(
                text="Map of contrasts: nearby contrasts reshape the tree in similar ways",
                font=dict(size=13),
                x=0.01,
            ),
            xaxis_title=ax_lab[0],
            yaxis_title=ax_lab[1],
            margin=dict(t=50, l=50, r=20, b=50),
            plot_bgcolor="white",
        )
        fig.update_xaxes(showgrid=True, gridcolor="#eeeeee", zeroline=True, zerolinecolor="#cccccc")
        fig.update_yaxes(
            showgrid=True,
            gridcolor="#eeeeee",
            zeroline=True,
            zerolinecolor="#cccccc",
            scaleanchor="x",
            scaleratio=1,
        )
        parts.append(figure_html(fig, include_plotlyjs=js(), height="460px"))
    if dist is not None and len(dist) >= 2:
        names = [str(c) for c in dist.columns]
        z = dist.to_numpy(dtype=float)
        txt = [[f"{v:.3g}" for v in row] for row in z]
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=names,
                y=names,
                colorscale="Viridis",
                reversescale=True,
                text=txt,
                texttemplate="%{text}",
                colorbar=dict(title=dict(text="KR distance")),
                hovertemplate="%{y} vs %{x}<br>distance between the two flows: %{z:.3g}<extra></extra>",
            )
        )
        fig.update_layout(
            title=dict(
                text="How differently do two contrasts reshape the tree? (0 = identically)",
                font=dict(size=13),
                x=0.01,
            ),
            margin=dict(t=50, l=10, r=10, b=10),
        )
        fig.update_yaxes(autorange="reversed")
        parts.append(
            figure_html(fig, include_plotlyjs=js(), height=f"{max(320, 60 * len(names) + 140)}px")
        )
    if not parts:
        return "<p class='muted'>Comparing contrasts needs at least two contrasts in the run.</p>"
    return "\n".join(parts)
