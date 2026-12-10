"""Static tree figure, report plots and interactive plotly fragments."""

from __future__ import annotations

import base64
import time

import numpy as np
import pandas as pd
import pytest

from microflow.results import RunResult
from microflow.tree.core import Tree
from microflow.viz import plots
from microflow.viz.interactive import nosology_html, sunburst_frame, taxonomy_sunburst_html
from microflow.viz.tree_static import _layout, draw_tree_flow, plot_tree_flow, tip_lineage_matrix
from tests.fixtures import make_synthetic_run
from tests.helpers import random_tree

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return RunResult.load(make_synthetic_run(tmp_path_factory.mktemp("viz") / "run"))


def _taxonomic_tree(n: int, seed: int = 0):
    """Random tree whose ranks are nested clades (as in GTDB): genus = maximal clade with <= 6 tips, etc."""
    rng = np.random.default_rng(seed)
    t = random_tree(n, rng)
    size = t.tip_hi - t.tip_lo
    lin = np.full((t.n_tips, 7), "", dtype=object)
    for r, k in {6: 1, 5: 6, 4: 30, 3: 120, 2: 400, 1: 1500}.items():
        good = size <= k
        top = good.copy()
        top[1:] &= ~good[t.parent[1:]]
        for v in np.flatnonzero(top):
            lin[t.tip_lo[v] : t.tip_hi[v], r] = f"{'dpcofgs'[r]}__T{r}_{v}"
    lin[:, 0] = "d__Bacteria"
    E = t.n_nodes - 1
    flow = rng.normal(0, 0.01, E)
    q = rng.uniform(0, 1, E)
    q[rng.choice(E, min(300, E), replace=False)] = 0.001
    edges = pd.DataFrame(
        {
            "edge": np.arange(E),
            "clade": [f"g__C{i}" for i in range(E)],
            "flow": flow,
            "q_bh": q,
            "kr_contribution": np.abs(flow) * t.length[1:],
            "top_clade": rng.random(E) < 0.5,
        }
    )
    return t, lin, edges


def test_plot_tree_flow_writes_png_and_svg(run, tmp_path):
    png, svg = plot_tree_flow(run, "Disease A", tmp_path / "tree_a.png")
    assert png.suffix == ".png" and svg.suffix == ".svg"
    assert png.read_bytes()[:8] == PNG
    assert "<svg" in svg.read_text()[:2000]


@pytest.mark.parametrize(
    "rank,layout",
    [
        (None, "cladogram"),
        ("phylum", "cladogram"),
        ("genus", "phylogram"),
        ("species", "cladogram"),
    ],
)
def test_plot_tree_flow_options(run, tmp_path, rank, layout):
    png, _ = plot_tree_flow(
        run.run_dir,
        "age",
        tmp_path / f"t_{rank}_{layout}",
        collapse_rank=rank,
        layout=layout,
        max_labels=5,
    )
    assert png.exists()


def test_invalid_rank_rejected(run, tmp_path):
    with pytest.raises(ValueError):
        plot_tree_flow(run, "Disease A", tmp_path / "x", collapse_rank="kingdom")


def test_collapse_gives_one_leaf_per_genus():
    t, lin, _ = _taxonomic_tree(600)
    L = _layout(t, lin, "genus", "cladogram")
    n_genera = len(set(lin[:, 5]))
    assert int(L.leaf.sum()) == n_genera
    # every hidden node is represented by its collapsed ancestor, which is visible
    assert np.all(L.visible[L.display_of])
    # leaves are spread over the circle in preorder
    th = L.theta[np.flatnonzero(L.leaf)]
    assert np.all(np.diff(th) > 0)


def test_tip_lineage_alignment_by_name(run):
    tree = Tree.from_newick(run.tree_newick)
    shuffled = run.tips.sample(frac=1.0, random_state=1)
    a = tip_lineage_matrix(run.tips, tree)
    b = tip_lineage_matrix(shuffled, tree)
    assert np.array_equal(a, b)
    extra = run.tips.assign(**{"delta::Disease A": 0.0})  # unknown columns are ignored
    assert np.array_equal(tip_lineage_matrix(extra, tree), a)


def test_large_tree_is_fast(tmp_path):
    t, lin, edges = _taxonomic_tree(10_000, seed=3)
    t0 = time.perf_counter()
    fig = draw_tree_flow(t, lin, edges, collapse_rank="genus", max_labels=25, title="10k tips")
    fig.savefig(tmp_path / "big.png", dpi=200)
    fig.savefig(tmp_path / "big.svg")
    assert time.perf_counter() - t0 < 30.0


def test_edge_table_mismatch_raises():
    t, lin, edges = _taxonomic_tree(50)
    with pytest.raises(ValueError):
        draw_tree_flow(t, lin, edges.iloc[:-1])


def _is_png_b64(s: str) -> bool:
    return base64.b64decode(s)[:8] == PNG


def test_small_plots_return_png_base64(run):
    s = run.summary["contrasts"]["Disease A"]
    assert _is_png_b64(plots.depth_profile_png(s["depth_profile"]))
    assert _is_png_b64(plots.module_influx_png(run.table("Disease A", "modules")))
    assert _is_png_b64(plots.volcano_png(run.table("Disease A", "edges")))
    assert _is_png_b64(plots.strata_png(run.table("Disease A", "strata")))
    assert _is_png_b64(plots.strata_png(run.table("Age", "strata")))
    assert _is_png_b64(plots.depth_profile_png({}))
    assert _is_png_b64(plots.module_influx_png(run.table("Disease A", "modules").iloc[:0]))
    assert plots.png_data_uri("abc") == "data:image/png;base64,abc"


def test_sunburst_frame_counts_and_colours(run):
    df = sunburst_frame(run.tips, run.table("Disease A", "taxa"))
    root = df[df["rank"] == "domain"]
    assert int(root["n_tips"].sum()) == len(run.tips)
    assert set(df["rank"]) <= {"domain", "phylum", "class", "order", "family", "genus"}
    taxa = run.table("Disease A", "taxa").set_index(["rank", "taxon"])
    g = df[df["rank"] == "genus"].iloc[0]
    assert g["net_mass_change"] == pytest.approx(taxa.loc[("genus", g["taxon"]), "net_mass_change"])
    for _, r in df[df["parent"] != ""].iterrows():  # children never exceed their parent
        assert r["n_tips"] <= int(df.loc[df["id"] == r["parent"], "n_tips"].iloc[0])


def test_sunburst_and_nosology_html(run):
    frag = taxonomy_sunburst_html(run, "Disease A", include_plotlyjs=False)
    assert "plotly-graph-div" in frag and len(frag) < 500_000
    full = taxonomy_sunburst_html(run, "Disease A")  # inline bundle, offline
    assert len(full) > 1_000_000 and "cdn.plot.ly" not in full.split("Plotly.newPlot")[-1]
    nos = nosology_html(run, include_plotlyjs=False)
    pcoa, dist = run.optional("pcoa"), run.optional("distances")
    expected = int(pcoa is not None and len(pcoa) >= 3) + int(dist is not None and len(dist) >= 2)
    assert expected >= 1
    assert nos.count("plotly-graph-div") == expected  # PCoA map (>= 3 contrasts) + distance heatmap
    assert "Disease B" in nos
