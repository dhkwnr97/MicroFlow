"""Static circular tree of a contrast's transport flow (matplotlib only).

The analysis tree is collapsed at a chosen rank (default: genus) for readability: every
maximal clade whose tips all belong to one taxon of that rank becomes a single wedge whose
radial length grows with the number of tips.  Branch colour encodes direction and
significance (BH-FDR on edges), branch width the branch's share of the transport
(``kr_contribution`` = branch length x |flow|, clipped at its 99th percentile).

Layouts
* ``cladogram`` (default): display leaves on one outer ring, internal nodes placed by height
  (number of branchings to the furthest display leaf), so deep GTDB trees stay readable.
* ``phylogram``: radius = distance from the root (GTDB branch lengths).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Wedge

from microflow.report.common import (
    COLOR_DOWN,
    COLOR_NS,
    COLOR_UP,
    RANKS,
    ContrastContext,
    as_run,
    clade_display,
    contrast_context,
    describe_clades,
    fmt_int,
    fmt_p,
    fmt_share,
    resolve_contrast,
    strip_rank,
    tip_lineage_matrix,
)
from microflow.results import RunResult
from microflow.tree.core import Tree

__all__ = ["plot_tree_flow", "tree_flow_figure", "draw_tree_flow", "tip_lineage_matrix"]

ARC_COLOR = "#8c8c8c"
R_LEAF = 0.86  # display leaves (cladogram) / max tip radius (phylogram)
R_RING = (1.0, 1.035)  # phylum ring
R_LABEL = 1.25


@dataclass
class _Layout:
    visible: np.ndarray
    collapsed: np.ndarray
    leaf: np.ndarray
    theta: np.ndarray
    r: np.ndarray
    r_outer: np.ndarray  # outer radius of the leaf glyph (wedge end for collapsed clades)
    slot: np.ndarray  # angular width of each display leaf slot
    display_of: np.ndarray  # node -> visible node that represents it


# ------------------------------------------------------------------ layout
def _layout(tree: Tree, lineage: np.ndarray, collapse_rank: str | None, layout: str) -> _Layout:
    N = tree.n_nodes
    parent = tree.parent
    is_tip = tree.is_tip
    lo, hi = tree.tip_lo, tree.tip_hi
    collapsed = np.zeros(N, dtype=bool)
    if collapse_rank:
        r = RANKS.index(collapse_rank)
        lab = np.array([str(x) for x in lineage[:, r]])
        u, inv = np.unique(lab, return_inverse=True)
        code = np.where(lab != "", inv, -1)
        change = (
            np.concatenate([[0], np.cumsum(code[1:] != code[:-1])])
            if code.size
            else np.zeros(0, int)
        )
        last = np.maximum(hi - 1, lo)
        uniform = (code[lo] >= 0) & (change[last] - change[lo] == 0) & (hi > lo)
        up = uniform.copy()
        up[0] = False  # never collapse the root itself
        collapsed = uniform & ~is_tip
        collapsed[0] = False
        collapsed[1:] &= ~up[parent[1:]]
    # hidden = strict descendants of a collapsed node
    mark = np.zeros(N + 1, dtype=np.int64)
    cv = np.flatnonzero(collapsed)
    np.add.at(mark, cv + 1, 1)
    np.add.at(mark, cv + tree.size[cv], -1)
    hidden = np.cumsum(mark[:N]) > 0
    visible = ~hidden
    leaf = visible & (is_tip | collapsed)
    # representative visible node for every node
    display_of = np.arange(N)
    for v in cv:
        display_of[v + 1 : v + tree.size[v]] = v
    # angular slots (preorder order of display leaves)
    leaves = np.flatnonzero(leaf)
    ntips = (hi - lo).astype(float)
    w = np.where(collapsed[leaves], 1.0 + 0.6 * np.log2(np.maximum(ntips[leaves], 1.0)), 1.0)
    gap = math.radians(8.0) if leaves.size > 8 else 0.0
    span = 2 * math.pi - gap
    W = float(w.sum()) or 1.0
    start = np.concatenate([[0.0], np.cumsum(w)[:-1]])
    theta = np.zeros(N)
    slot = np.zeros(N)
    theta[leaves] = gap / 2 + (start + w / 2) / W * span
    slot[leaves] = w / W * span
    # internal visible nodes: midpoint of first and last child (children have larger indices)
    cmin = np.full(N, np.inf)
    cmax = np.full(N, -np.inf)
    height = np.zeros(N)
    vis_int = visible & ~leaf
    for v in range(N - 1, 0, -1):
        if not visible[v]:
            continue
        if vis_int[v]:
            theta[v] = 0.5 * (cmin[v] + cmax[v])
        p = parent[v]
        if theta[v] < cmin[p]:
            cmin[p] = theta[v]
        if theta[v] > cmax[p]:
            cmax[p] = theta[v]
        if height[v] + 1 > height[p]:
            height[p] = height[v] + 1
    if N > 1:
        theta[0] = 0.5 * (cmin[0] + cmax[0]) if np.isfinite(cmin[0]) else 0.0
    r_outer = np.zeros(N)
    if layout == "phylogram":
        rd = tree.root_distance()
        tip_rd = rd[tree.tip_nodes]
        ext = rd.copy()
        for v in cv:
            ext[v] = float(tip_rd[lo[v] : hi[v]].max())
        top = float(ext[leaf].max()) if leaf.any() else 1.0
        top = top if top > 0 else 1.0
        r = rd / top * R_LEAF
        r_outer[leaf] = ext[leaf] / top * R_LEAF
        r_outer[collapsed & leaf] = np.maximum(
            r_outer[collapsed & leaf], r[collapsed & leaf] + 0.01
        )
    else:
        H = float(height[0]) or 1.0
        r = (H - height) / H * R_LEAF
        nmax = float(ntips[collapsed].max()) if collapsed.any() else 1.0
        scale = math.log10(nmax + 1.0) or 1.0
        r_outer[leaf] = R_LEAF
        cl = collapsed & leaf
        r_outer[cl] = R_LEAF + 0.025 + 0.085 * np.log10(ntips[cl] + 1.0) / scale
    return _Layout(visible, collapsed, leaf, theta, r, r_outer, slot, display_of)


def _xy(theta, r):
    return np.cos(theta) * r, np.sin(theta) * r


def _arc(r: float, t0: float, t1: float, step: float = math.radians(1.0)) -> np.ndarray:
    n = max(2, int(math.ceil(abs(t1 - t0) / step)) + 1)
    t = np.linspace(t0, t1, n)
    return np.column_stack([np.cos(t) * r, np.sin(t) * r])


def _spread(angles: np.ndarray, min_sep: float) -> np.ndarray:
    """Push sorted label angles apart by at least ``min_sep`` while staying near the originals."""
    a = np.asarray(angles, dtype=float).copy()
    if a.size < 2:
        return a
    order = np.argsort(a)
    s = a[order]
    orig = s.copy()
    for _ in range(50):
        moved = False
        for i in range(1, s.size):
            if s[i] - s[i - 1] < min_sep:
                s[i] = s[i - 1] + min_sep
                moved = True
        s += float(np.mean(orig - s)) * 0.5
        for i in range(s.size - 2, -1, -1):
            if s[i + 1] - s[i] < min_sep:
                s[i] = s[i + 1] - min_sep
                moved = True
        if not moved:
            break
    out = np.empty_like(a)
    out[order] = s
    return out


# ------------------------------------------------------------------ drawing
def draw_tree_flow(
    tree: Tree,
    lineage: np.ndarray,
    edges: pd.DataFrame,
    *,
    collapse_rank: str | None = "genus",
    max_labels: int = 25,
    fdr: float = 0.05,
    layout: str = "cladogram",
    up_label: str = "higher in cases",
    down_label: str = "lower in cases",
    title: str | None = None,
    subtitle: str | None = None,
    figsize=(13.0, 10.4),
) -> Figure:
    """Draw a circular flow tree from raw arrays; see :func:`plot_tree_flow`."""
    if collapse_rank in ("none", "", None):
        collapse_rank = None
    elif collapse_rank not in RANKS:
        raise ValueError(f"collapse_rank must be one of {RANKS} or None")
    if layout not in ("cladogram", "phylogram"):
        raise ValueError("layout must be 'cladogram' or 'phylogram'")
    N = tree.n_nodes
    e = edges.sort_values("edge") if "edge" in edges.columns else edges
    if len(e) != N - 1:
        raise ValueError(f"edge table has {len(e)} rows but the tree has {N - 1} edges")
    flow = np.zeros(N)
    q = np.ones(N)
    kr = np.zeros(N)
    top = np.zeros(N, dtype=bool)
    label = np.empty(N, dtype=object)
    label[0] = "root"
    flow[1:] = e["flow"].to_numpy(dtype=float)
    q[1:] = np.nan_to_num(e["q_bh"].to_numpy(dtype=float), nan=1.0)
    kr[1:] = (
        np.nan_to_num(e["kr_contribution"].to_numpy(dtype=float), nan=0.0)
        if "kr_contribution" in e
        else np.abs(flow[1:]) * tree.length[1:]
    )
    top[1:] = e["top_clade"].to_numpy(dtype=bool) if "top_clade" in e else False
    raw = (
        e["clade"].astype(str).to_numpy()
        if "clade" in e
        else np.array([f"edge {i}" for i in range(N - 1)])
    )
    label[1:] = describe_clades(tree, lineage, raw)
    sig = (q <= fdr) & np.isfinite(flow) & (flow != 0)
    sig[0] = False
    cat = np.where(sig, np.where(flow > 0, 1, -1), 0)

    L = _layout(tree, lineage, collapse_rank, layout)
    parent = tree.parent
    nodes = np.flatnonzero(L.visible)
    nodes = nodes[nodes > 0]
    kr_vis = kr[nodes]
    clip = float(np.quantile(kr_vis, 0.99)) if kr_vis.size else 0.0
    clip = clip if clip > 0 else (float(kr_vis.max()) if kr_vis.size and kr_vis.max() > 0 else 1.0)
    lw = 0.35 + 3.4 * np.clip(kr / clip, 0.0, 1.0)
    lw = np.where(cat != 0, np.maximum(lw, 0.9), lw)

    fig = Figure(figsize=figsize, layout=None)
    ax = fig.add_axes((0.0, 0.11, 1.0, 0.80))
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_xlim(-2.1 if max_labels else -1.5, 2.1 if max_labels else 1.5)
    ax.set_ylim(-1.5, 1.5)

    # arcs of internal visible nodes
    arcs = []
    vis_int = L.visible & ~L.leaf
    cmin = np.full(N, np.inf)
    cmax = np.full(N, -np.inf)
    np.minimum.at(cmin, parent[nodes], L.theta[nodes])
    np.maximum.at(cmax, parent[nodes], L.theta[nodes])
    for v in np.flatnonzero(vis_int):
        if L.r[v] > 0 and np.isfinite(cmin[v]) and cmax[v] > cmin[v]:
            arcs.append(_arc(L.r[v], cmin[v], cmax[v]))
    if arcs:
        ax.add_collection(
            LineCollection(arcs, colors=ARC_COLOR, linewidths=0.45, zorder=1, capstyle="butt")
        )
    # radial branches, grouped by category so significant ones are drawn on top
    rp = L.r[parent[nodes]]
    x0, y0 = _xy(L.theta[nodes], rp)
    x1, y1 = _xy(L.theta[nodes], L.r[nodes])
    segs = np.stack([np.column_stack([x0, y0]), np.column_stack([x1, y1])], axis=1)
    colors = {0: COLOR_NS, 1: COLOR_UP, -1: COLOR_DOWN}
    for c, z in ((0, 2), (-1, 3), (1, 3)):
        m = cat[nodes] == c
        if m.any():
            ax.add_collection(
                LineCollection(
                    segs[m], colors=colors[c], linewidths=lw[nodes][m], zorder=z, capstyle="butt"
                )
            )
    # collapsed clades as wedges; outline = contains significant sub-branches
    cl = np.flatnonzero(L.collapsed & L.leaf)
    if cl.size:
        n_sig_inside = np.zeros(N, dtype=np.int64)
        hidden_sig = np.flatnonzero(sig & ~L.visible)
        np.add.at(n_sig_inside, L.display_of[hidden_sig], 1)
        patches, fcs, ecs, lws = [], [], [], []
        face = {0: "#e3e3e3", 1: "#e7a6a0", -1: "#9fbcdc"}
        for v in cl:
            half = 0.5 * L.slot[v] * 0.86
            t0, t1 = math.degrees(L.theta[v] - half), math.degrees(L.theta[v] + half)
            patches.append(
                Wedge((0.0, 0.0), L.r_outer[v], t0, t1, width=max(L.r_outer[v] - L.r[v], 1e-4))
            )
            fcs.append(face[int(cat[v])])
            has = n_sig_inside[v] > 0
            ecs.append("#404040" if has else "none")
            lws.append(0.5 if has else 0.0)
        ax.add_collection(
            PatchCollection(patches, facecolors=fcs, edgecolors=ecs, linewidths=lws, zorder=4)
        )
    # phylum ring
    leaves = np.flatnonzero(L.leaf)
    if leaves.size:
        ph = np.array(
            [
                str(lineage[tree.tip_lo[v], 1]) if tree.tip_hi[v] > tree.tip_lo[v] else ""
                for v in leaves
            ]
        )
        runs = []
        s0 = 0
        for i in range(1, leaves.size + 1):
            if i == leaves.size or ph[i] != ph[s0]:
                runs.append((s0, i - 1, ph[s0]))
                s0 = i
        ring, rfc = [], []
        for k, (a, b, name) in enumerate(runs):
            t0 = L.theta[leaves[a]] - 0.5 * L.slot[leaves[a]]
            t1 = L.theta[leaves[b]] + 0.5 * L.slot[leaves[b]]
            ring.append(
                Wedge(
                    (0, 0),
                    R_RING[1],
                    math.degrees(t0),
                    math.degrees(t1),
                    width=R_RING[1] - R_RING[0],
                )
            )
            rfc.append("#ffffff" if not name else ("#bdbdbd" if k % 2 == 0 else "#7f7f7f"))
            if name and (t1 - t0) >= 2 * math.pi * 0.035:
                tm = 0.5 * (t0 + t1)
                rot = math.degrees(tm) - 90.0
                if math.sin(tm) < 0:
                    rot += 180.0
                ax.text(
                    *_xy(tm, R_RING[1] + 0.045),
                    strip_rank(name),
                    rotation=rot,
                    rotation_mode="anchor",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#505050",
                    style="italic",
                    zorder=6,
                )
        ax.add_collection(
            PatchCollection(ring, facecolors=rfc, edgecolors="white", linewidths=0.3, zorder=5)
        )
    # labels for the leading significant clades: two columns (left/right), spread vertically
    cand = np.flatnonzero(sig & top)
    cand = cand[np.argsort(-kr[cand], kind="stable")]
    picked: dict[int, list[int]] = {}
    for v in cand:
        d = int(L.display_of[v])
        if d not in picked and len(picked) >= max_labels:
            continue
        picked.setdefault(d, []).append(int(v))
    if picked and max_labels:
        items = []
        for d, vs in picked.items():
            n = len(vs)
            own = d in vs
            if L.collapsed[d] and n > 1:
                n_up = sum(1 for u in vs if flow[u] > 0)
                n_dn = n - n_up
                base = clade_display(_collapsed_name(tree, lineage, d, collapse_rank))
                if own:
                    direction = int(cat[d])
                    text = f"{base} (+{n - 1} sub-branch{'es' if n > 2 else ''})"
                elif n_dn == 0 or n_up == 0:
                    direction = 1 if n_dn == 0 else -1
                    text = f"{base}: {n} sub-branches"
                else:
                    direction = 0
                    text = f"{base}: {n_up}\u25b2 {n_dn}\u25bc sub-branches"
            else:
                direction = int(cat[vs[0]])
                text = str(label[vs[0]])
            if len(text) > 54:
                text = text[:52] + "\u2026"
            ro = float(max(L.r_outer[d], L.r[d])) if L.leaf[d] else float(L.r[d])
            items.append((d, L.theta[d], ro, direction, text))
        x_lab = R_RING[1] + 0.16
        for side in (1, -1):
            grp = [it for it in items if (math.cos(it[1]) >= 0) == (side > 0)]
            if not grp:
                continue
            ys = np.array([math.sin(it[1]) * R_LABEL for it in grp])
            ys = _spread(ys, 0.085)
            span = 1.42
            if ys.size and (ys.max() > span or ys.min() < -span):
                ys = np.interp(
                    ys, (ys.min(), ys.max()), (max(ys.min(), -span), min(ys.max(), span))
                )
                ys = _spread(ys, 0.085)
            for (_d, ta, ro, direction, text), yl in zip(grp, ys, strict=True):
                col = COLOR_UP if direction > 0 else COLOR_DOWN if direction < 0 else "#404040"
                glyph = "\u25b2" if direction > 0 else "\u25bc" if direction < 0 else "\u25c6"
                ax.plot(
                    *_xy(ta, ro),
                    marker="o",
                    ms=3.2,
                    color=col,
                    zorder=7,
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                )
                ex, ey = _xy(ta, R_RING[1] + 0.06)
                sx, sy = _xy(ta, ro + 0.01)
                ax.plot(
                    [sx, ex, side * (x_lab - 0.02)],
                    [sy, ey, yl],
                    color="#7a7a7a",
                    lw=0.45,
                    zorder=6,
                )
                ax.text(
                    side * x_lab,
                    yl,
                    f"{glyph} {text}",
                    ha="left" if side > 0 else "right",
                    va="center",
                    fontsize=7.6,
                    color=col,
                    zorder=8,
                )
    # titles and legend
    if title:
        fig.text(0.5, 0.975, title, ha="center", va="top", fontsize=14, weight="bold")
    if subtitle:
        fig.text(0.5, 0.945, subtitle, ha="center", va="top", fontsize=9.5, color="#404040")
    handles = [
        Line2D([], [], color=COLOR_UP, lw=3, label=f"▲ {up_label} (FDR ≤ {fmt_share(fdr)})"),
        Line2D([], [], color=COLOR_DOWN, lw=3, label=f"▼ {down_label} (FDR ≤ {fmt_share(fdr)})"),
        Line2D([], [], color=COLOR_NS, lw=3, label="not significant"),
        Line2D(
            [], [], color="#606060", lw=0.6, label="thicker line = more relative abundance moved"
        ),
    ]
    if cl.size:
        handles += [
            Patch(
                facecolor="#e3e3e3",
                edgecolor="none",
                label=f"collapsed {collapse_rank} (longer wedge = more tips)",
            ),
            Patch(
                facecolor="#e3e3e3",
                edgecolor="#303030",
                lw=0.7,
                label="contains significant sub-branches",
            ),
        ]
    handles.append(Patch(facecolor="#bdbdbd", edgecolor="white", label="outer ring: phylum"))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        handlelength=2.2,
        columnspacing=2.0,
    )
    return fig


def _collapsed_name(tree: Tree, lineage: np.ndarray, v: int, rank: str | None) -> str:
    if not rank:
        return ""
    return str(lineage[tree.tip_lo[v], RANKS.index(rank)])


# ------------------------------------------------------------------ public API
def _subtitle(run: RunResult, name: str, ctx: ContrastContext) -> str:
    s = run.summary["contrasts"][name]
    parts = [
        f"{fmt_int(s.get('n_samples'))} samples in {fmt_int(s.get('n_strata'))} strata",
        f"overall shift p = {fmt_p(s.get('p_omnibus'))}",
        f"{fmt_int(s.get('n_edges_q05'))} branches changed (FDR {fmt_share(ctx.fdr)})",
    ]
    return " · ".join(parts)


def tree_flow_figure(
    run: RunResult | str | Path,
    contrast: str,
    *,
    collapse_rank: str | None = "genus",
    max_labels: int = 25,
    layout: str = "cladogram",
) -> Figure:
    run = as_run(run)
    name = resolve_contrast(run, contrast)
    tree = Tree.from_newick(run.tree_newick)
    lineage = tip_lineage_matrix(run.tips, tree)
    ctx = contrast_context(run.manifest, run.summary, name)
    return draw_tree_flow(
        tree,
        lineage,
        run.table(name, "edges"),
        collapse_rank=collapse_rank,
        max_labels=max_labels,
        fdr=ctx.fdr,
        layout=layout,
        up_label=ctx.up,
        down_label=ctx.down,
        title=f"Phylogenetic transport: {name}",
        subtitle=_subtitle(run, name, ctx),
    )


def plot_tree_flow(
    run: RunResult | str | Path,
    contrast: str,
    out_path: str | Path,
    *,
    collapse_rank: str | None = "genus",
    max_labels: int = 25,
    layout: str = "cladogram",
    dpi: int = 200,
) -> tuple[Path, Path]:
    """Draw the circular flow tree of ``contrast`` and save it as PNG and SVG.

    ``out_path`` may end in ``.png``/``.svg`` or have no suffix; both files are written next to
    each other.  Returns ``(png_path, svg_path)``.
    """
    fig = tree_flow_figure(
        run, contrast, collapse_rank=collapse_rank, max_labels=max_labels, layout=layout
    )
    out = Path(out_path)
    base = out.with_suffix("") if out.suffix.lower() in (".png", ".svg") else out
    base.parent.mkdir(parents=True, exist_ok=True)
    png, svg = base.with_suffix(".png"), base.with_suffix(".svg")
    fig.savefig(png, dpi=dpi, facecolor="white")
    fig.savefig(svg, dpi=dpi, facecolor="white")
    return png, svg
