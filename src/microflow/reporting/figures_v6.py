r"""v6-distinctive manuscript figures (the ones a methods reviewer remembers).

Each function consumes a result object the pipeline already produces and writes
a publication figure. Real code (matplotlib is a core dep); it renders once you
run the engine on real data.

    fig_transport_biomarkers : Figure 4 — top clades health->disease, W1-bar,
                               BH FDR, direction. The biomarker engine figure.
    fig_w1_decomposition     : Figure 3 — the unification: W1 = sum_e b_e|f_e|
                               decomposed across edges.
    fig_abstention_curve     : Figure 5 — abstention vs target coverage.
    fig_population_map        : Figure 6 — UMAP-on-UniFrac, colored by population.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    import pandas as pd

    from microflow.engine.biomarkers import BiomarkerResult
    from microflow.map.gps import MicrobiomeMap


def fig_transport_biomarkers(
    result: BiomarkerResult, *, out_path: str | Path, top_k: int = 15
) -> Path:
    r"""Figure 4 — top differential clades by W1-contribution, BH-FDR annotated."""
    df = result.to_frame().head(top_k).iloc[::-1]  # ascending for barh
    colors = [
        "#c0392b" if d.startswith("up_in_") and f > 0 else "#2980b9"
        for d, f in zip(df["direction"], df["f_e"], strict=True)
    ]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(df))))
    ax.barh(df["clade_name"].astype(str), df["w_e"], color=colors)
    for y, (q, w) in enumerate(zip(df["bh_q"], df["w_e"], strict=True)):
        ax.text(w, y, f"  q={q:.2g}", va="center", fontsize=7)
    ax.set_xlabel(r"W$_1$ contribution  $w_e = b_e\,|f_e|$")
    ax.set_title("Transport-plan biomarkers (red = up in case, blue = up in control)")
    fig.tight_layout()
    out = Path(out_path)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_w1_decomposition(result: BiomarkerResult, *, out_path: str | Path) -> Path:
    r"""Figure 3 — the unification: the W1 distance decomposed into per-edge contributions."""
    plan = result.plan
    order = plan.w_e.argsort()[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(order)), plan.w_e[order].cumsum(), marker=".", lw=1)
    ax.axhline(plan.total_w1, ls="--", color="gray", label=r"total $W_1^T$")
    ax.set_xlabel("edges ranked by contribution")
    ax.set_ylabel(r"cumulative $\sum_e b_e|f_e|$")
    ax.set_title(r"Weighted UniFrac $=$ tree-Wasserstein, decomposed per lineage")
    ax.legend()
    fig.tight_layout()
    out = Path(out_path)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_abstention_curve(curve: pd.DataFrame, *, out_path: str | Path) -> Path:
    r"""Figure 5 — abstention rate vs target coverage (the operational metric)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    c = curve.sort_values("target_coverage")
    ax.plot(c["target_coverage"], c["abstention_rate"], marker="o")
    ax.set_xlabel("target coverage (1 - alpha)")
    ax.set_ylabel("abstention rate (non-singleton sets)")
    ax.set_title("Cohort-conditional conformal: abstention curve")
    fig.tight_layout()
    out = Path(out_path)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_population_map(
    mmap: MicrobiomeMap, *, populations: list[str] | None, out_path: str | Path
) -> Path:
    r"""Figure 6 — the microbiome-GPS map (UMAP-on-UniFrac), colored by population."""
    emb = mmap.embedding
    fig, ax = plt.subplots(figsize=(6, 5))
    if populations is not None:
        labels = sorted(set(populations))
        cmap = plt.get_cmap("tab10")
        for i, lab in enumerate(labels):
            sel = [j for j, p in enumerate(populations) if p == lab]
            ax.scatter(emb[sel, 0], emb[sel, 1], s=8, color=cmap(i % 10), label=lab)
        ax.legend(fontsize=7, markerscale=2)
    else:
        ax.scatter(emb[:, 0], emb[:, 1], s=8)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"Microbiome GPS (trustworthiness={mmap.trustworthiness:.2f})")
    fig.tight_layout()
    out = Path(out_path)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
