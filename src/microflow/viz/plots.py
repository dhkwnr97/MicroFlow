"""Small matplotlib figures for the HTML report, returned as base64-encoded PNG strings.

Every helper takes run tables (pandas) or summary dictionaries and only *draws* their
numbers; nothing is recomputed.  Use :func:`png_data_uri` to embed the result in HTML.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from microflow.report.common import (
    COLOR_DOWN,
    COLOR_NS,
    COLOR_UP,
    DEPTH_ORDER,
    DEPTH_TICKS,
    ContrastContext,
    fmt_p,
    is_num,
)

__all__ = [
    "fig_to_base64",
    "png_data_uri",
    "depth_profile_png",
    "module_influx_png",
    "volcano_png",
    "strata_png",
]


def fig_to_base64(fig: Figure, dpi: int = 110) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def png_data_uri(b64: str) -> str:
    return f"data:image/png;base64,{b64}"


def _fig(w: float, h: float) -> tuple[Figure, object]:
    fig = Figure(figsize=(w, h))
    ax = fig.add_subplot(111)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8.5)
    return fig, ax


def _empty(ax, msg: str) -> None:
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        msg,
        ha="center",
        va="center",
        fontsize=10,
        color="#555555",
        transform=ax.transAxes,
    )


def depth_profile_png(
    depth: dict[str, float], *, title: str = "At which taxonomic depth does the shift happen?"
) -> str:
    """Bar chart of the depth profile: share of transport per deepest shared rank."""
    fig, ax = _fig(7.2, 3.3)
    labels = [k for k in DEPTH_ORDER if k in (depth or {})]
    vals = np.array([float(depth[k]) if is_num(depth[k]) else 0.0 for k in labels])
    if not labels or vals.sum() <= 0:
        _empty(ax, "No transport to profile (the estimated flow is zero).")
        return fig_to_base64(fig)
    x = np.arange(len(labels))
    bars = ax.bar(x, 100 * vals, color="#4d4d4d", width=0.7)
    for b, v in zip(bars, vals, strict=True):
        if v > 0:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 1,
                f"{100 * v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x, [DEPTH_TICKS.get(k, k) for k in labels], fontsize=8)
    ax.set_ylabel("share of the total shift (%)", fontsize=9)
    ax.set_ylim(0, max(100 * vals.max() * 1.18, 5))
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("deepest rank shared by all members of a branch", fontsize=8.5, color="#444444")
    return fig_to_base64(fig)


def module_influx_png(modules: pd.DataFrame, ctx: ContrastContext | None = None) -> str:
    """Horizontal bars of module net influx (percentage points) annotated with permutation p."""
    n = 0 if modules is None else len(modules)
    fig, ax = _fig(7.2, max(1.6, 0.55 * n + 1.1))
    if not n:
        _empty(ax, "No predefined taxon modules were analysed.")
        return fig_to_base64(fig)
    m = modules.reset_index(drop=True)
    infl = pd.to_numeric(m["net_influx"], errors="coerce").to_numpy(dtype=float)
    pv = pd.to_numeric(m.get("p", pd.Series(np.nan, index=m.index)), errors="coerce").to_numpy(
        dtype=float
    )
    y = np.arange(n)[::-1]
    a = ctx.alpha if ctx else 0.05
    sig = np.isfinite(pv) & (pv <= a)
    cols = [
        COLOR_UP if (s and v > 0) else COLOR_DOWN if (s and v < 0) else COLOR_NS
        for s, v in zip(sig, infl, strict=True)
    ]
    vals = np.nan_to_num(100 * infl)
    ax.barh(y, vals, color=cols, height=0.6)
    ax.axvline(0, color="#333333", lw=0.8)
    span = float(np.max(np.abs(vals))) or 1.0
    for yi, v, p in zip(y, vals, pv, strict=True):
        ax.text(
            v + (0.03 * span if v >= 0 else -0.03 * span),
            yi,
            f"p = {fmt_p(p)}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8,
        )
    ax.set_yticks(y, [str(s).replace("_", " ") for s in m["module"]], fontsize=8.5)
    ax.set_xlim(-1.45 * span, 1.45 * span)
    unit = ctx.per_unit if ctx else ""
    ax.set_xlabel(
        f"net change in the module's relative abundance (percentage points{unit})", fontsize=8.5
    )
    up = ctx.up if ctx else "higher in cases"
    ax.set_title(
        f"Predefined taxon modules (right = {up}; coloured if p ≤ {a:g})", fontsize=10, loc="left"
    )
    return fig_to_base64(fig)


def volcano_png(
    edges: pd.DataFrame, ctx: ContrastContext | None = None, *, fdr: float | None = None
) -> str:
    """Branch-level volcano: flow (pp) against -log10 p (GPD tail where used); colour = FDR-significant."""
    fdr = fdr if fdr is not None else (ctx.fdr if ctx else 0.05)
    fig, ax = _fig(6.4, 4.2)
    if edges is None or not len(edges):
        _empty(ax, "No branches.")
        return fig_to_base64(fig)
    f = 100 * pd.to_numeric(edges["flow"], errors="coerce").to_numpy(dtype=float)
    p = pd.to_numeric(edges["p_gpd"], errors="coerce").to_numpy(dtype=float)
    q = pd.to_numeric(edges["q_bh"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(f) & np.isfinite(p)
    y = -np.log10(np.clip(p, 1e-300, 1.0))
    sig = ok & np.isfinite(q) & (q <= fdr)
    ns = ok & ~sig
    ax.scatter(
        f[ns], y[ns], s=7, color=COLOR_NS, alpha=0.6, lw=0, label="not significant", rasterized=True
    )
    up, dn = sig & (f > 0), sig & (f < 0)
    lab_up = ctx.up if ctx else "higher in cases"
    lab_dn = ctx.down if ctx else "lower in cases"
    ax.scatter(
        f[up], y[up], s=12, color=COLOR_UP, marker="^", lw=0, label=f"{lab_up} (FDR ≤ {fdr:g})"
    )
    ax.scatter(
        f[dn], y[dn], s=12, color=COLOR_DOWN, marker="v", lw=0, label=f"{lab_dn} (FDR ≤ {fdr:g})"
    )
    ax.axvline(0, color="#999999", lw=0.6)
    unit = ctx.per_unit if ctx else ""
    ax.set_xlabel(
        f"change in relative abundance of the branch's clade (percentage points{unit})",
        fontsize=8.5,
    )
    ax.set_ylabel("−log10 p (permutation, GPD tail)", fontsize=8.5)
    ax.set_title("Every branch of the tree", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    return fig_to_base64(fig)


def strata_png(strata: pd.DataFrame, ctx: ContrastContext | None = None) -> str:
    """Samples per stratum (study / batch / subject), split into cases and controls when binary."""
    n = 0 if strata is None else len(strata)
    fig, ax = _fig(7.2, max(1.6, min(0.32 * n + 1.0, 9.0)))
    if not n:
        _empty(ax, "No strata.")
        return fig_to_base64(fig)
    s = strata.reset_index(drop=True)
    tot = pd.to_numeric(s["n"], errors="coerce").fillna(0).to_numpy(dtype=float)
    cases = (
        pd.to_numeric(s["n_case"], errors="coerce").to_numpy(dtype=float) if "n_case" in s else None
    )
    y = np.arange(n)[::-1]
    names = [str(x) for x in s["stratum"]]
    if cases is not None and np.isfinite(cases).all() and (ctx is None or ctx.kind == "binary"):
        ax.barh(y, cases, color=COLOR_UP, height=0.65, label="cases")
        ax.barh(y, tot - cases, left=cases, color="#7f7f7f", height=0.65, label="controls")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    else:
        ax.barh(y, tot, color="#4d4d4d", height=0.65)
    ax.set_yticks(y, names, fontsize=7.5 if n > 15 else 8.5)
    ax.set_xlabel("samples", fontsize=8.5)
    ax.set_title(
        "Samples per stratum (each stratum is compared only within itself)", fontsize=10, loc="left"
    )
    return fig_to_base64(fig)
