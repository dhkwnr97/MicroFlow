"""HTML report, Markdown summary and deterministic narrative on a synthetic run."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from microflow.report import narrative as N
from microflow.report.common import (
    clade_display,
    contrast_context,
    fmt_p,
    fmt_pp,
    fmt_share,
    run_clade_descriptions,
)
from microflow.report.html import render_markdown_summary, render_report
from microflow.results import RunResult
from tests.fixtures import make_synthetic_run

CAUSAL = re.compile(r"\b(causes?|caused|leads? to|drives?|results? in)\b", re.IGNORECASE)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return make_synthetic_run(tmp_path_factory.mktemp("run") / "synthetic")


@pytest.fixture(scope="module")
def report(run_dir):
    path = render_report(run_dir)
    return path, path.read_text(encoding="utf-8")


def _strip_scripts(html: str) -> str:
    return re.sub(r"<script\b.*?</script>", "", html, flags=re.S | re.I)


def test_report_written_to_run_dir(run_dir, report):
    path, html = report
    assert path == run_dir / "report.html"
    assert html.startswith("<!DOCTYPE html>")
    assert path.stat().st_size > 100_000


def test_report_has_every_section(run_dir, report):
    _, html = report
    run = RunResult.load(run_dir)
    for sec in ("overview", "data-quality", "shared", "methods", "limitations", "reproducibility"):
        assert f'id="{sec}"' in html, sec
    for name in run.contrast_names:
        slug = run.summary["contrasts"][name]["slug"]
        assert f'id="contrast-{slug}"' in html
        assert f'id="clades-{slug}"' in html
    for text in (
        "Methods in brief",
        "Limitations",
        "Reproducibility",
        "Top significant clades",
        "Named taxa selected by TreeBH",
        "Predefined taxon modules",
        "Map of contrasts",
        "Placed abundance",
        "manifest.json",
    ):
        assert text in html, text
    # one static tree per contrast, embedded as PNG
    assert html.count('alt="circular tree of') == len(run.contrast_names)


def test_no_nan_strings_in_visible_content(report):
    _, html = report
    body = _strip_scripts(html)
    tables = re.findall(r"<table\b.*?</table>", body, flags=re.S)
    assert tables
    for t in tables:
        assert not re.search(r"\bnan\b|NaN|\bNone\b|nan%|inf%", t), t[:300]
    visible = re.sub(r"<[^>]+>", " ", body)
    assert not re.search(r"\bnan\b|\bNaN\b|nan%", visible)


def test_report_is_self_contained(report):
    _, html = report
    body = _strip_scripts(html)
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", body, re.I)
    assert "<link" not in body.lower()
    assert "url(http" not in body.lower()
    for src in re.findall(r"""<img[^>]+src="([^"]+)\"""", body):
        assert src.startswith("data:image/png;base64,")
    # plotly.js embedded exactly once, every figure rendered from it
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, flags=re.S)
    bundles = [s for s in scripts if len(s) > 1_000_000]
    assert len(bundles) == 1
    assert not re.search(r"<script[^>]+src=", html)
    assert html.count("Plotly.newPlot") >= 4


def test_tree_figures_written(run_dir, report):
    for name, s in RunResult.load(run_dir).summary["contrasts"].items():
        png = run_dir / "figures" / f"tree_{s['slug']}.png"
        svg = run_dir / "figures" / f"tree_{s['slug']}.svg"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
        assert "<svg" in svg.read_text()[:2000]


def test_top_clade_table_matches_edges(run_dir, report):
    _, html = report
    run = RunResult.load(run_dir)
    e = run.table("Disease A", "edges")
    sig = e[(e.q_bh <= 0.05) & e.top_clade].sort_values("kr_contribution", ascending=False)
    assert len(sig) > 0
    first = sig.iloc[0]
    desc = run_clade_descriptions(run)
    assert desc[int(first["edge"])] in html
    assert desc[int(first["edge"])] != clade_display(
        first["clade"]
    )  # partial clade: dominant taxon named
    assert "mostly" in desc[int(first["edge"])]
    assert fmt_pp(first["flow"]) in html
    assert fmt_p(first["q_bh"]) in html


def test_custom_output_and_language_fallback(run_dir, tmp_path):
    with pytest.warns(UserWarning):
        out = render_report(run_dir, tmp_path / "custom.html", lang="xx", collapse_rank="phylum")
    assert out.exists() and out.parent == tmp_path


def test_markdown_summary(run_dir):
    md = render_markdown_summary(run_dir)
    run = RunResult.load(run_dir)
    assert md.startswith("# MicroFlow results")
    for name in run.contrast_names:
        assert f"## {name}" in md
    assert "## Shared across contrasts" in md and "## Caveats" in md
    assert not re.search(r"\bnan\b|NaN", md)
    assert not CAUSAL.search(md.replace("cause, follow from", ""))


def test_narrative_uses_only_given_numbers(run_dir):
    run = RunResult.load(run_dir)
    for name in run.contrast_names:
        s = run.summary["contrasts"][name]
        ctx = contrast_context(run.manifest, run.summary, name)
        lines = N.contrast_summary(
            s,
            run.table(name, "edges"),
            run.table(name, "taxa"),
            ctx=ctx,
            modules=run.table(name, "modules"),
        )
        text = " ".join(lines)
        assert f"p = {fmt_p(s['p_omnibus'])}" in text
        assert fmt_share(s["coherence"]) in text
        assert not CAUSAL.search(text)
        assert "relative abundance" in text
    ov = " ".join(N.overview(run.summary, run.manifest))
    assert f"{run.summary['n_samples_total']:,} samples" in ov
    sh = " ".join(N.shared_summary(run.summary, run.optional("shared_edges")))
    assert fmt_share(run.summary["consensus_lp"]["shared_fraction"]) in sh
    assert "Shared" in sh or "shared" in sh


def test_narrative_handles_missing_values():
    s = {
        "n_samples": 10,
        "n_strata": 1,
        "p_omnibus": None,
        "kr_norm": float("nan"),
        "n_edges_q05": 0,
        "covariates": [],
        "depth_profile": {"root": float("nan")},
    }
    text = " ".join(N.contrast_summary(s, None, None))
    assert "nan" not in text.lower().replace("n/a", "")
    assert "could not be tested" in text


def test_formatting_helpers():
    assert fmt_p(None) == "n/a" and fmt_p(float("nan")) == "n/a"
    assert fmt_p(0.005) == "0.005" and fmt_p(0.1149) == "0.11" and fmt_p(0.0001) == "0.0001"
    assert fmt_p(0.000117) == "0.00012" and fmt_p(3.4e-6) == "3.4e-6"
    assert fmt_pp(0.154) == "+15.4 pp" and fmt_pp(-0.0451) == "−4.51 pp" and fmt_pp(np.nan) == "n/a"
    assert fmt_share(0.7716) == "77%" and fmt_share(0.004) == "0.4%"
    assert clade_display("g__Blautia") == "Blautia (genus)"
    assert (
        clade_display("~f__Lachnospiraceae [12 tips]")
        == "part of Lachnospiraceae (family; 12 tips)"
    )


def test_single_contrast_run_has_no_shared_section(tmp_path):
    from microflow.analyze import analyze_many, prepare
    from microflow.concepts.design import AnalysisSpec, ContrastSpec
    from microflow.results import save_run
    from tests.fixtures import synthetic_placement, synthetic_profiles

    pl = synthetic_placement()
    ps = synthetic_profiles(pl)
    spec = AnalysisSpec(
        contrasts=[
            ContrastSpec(
                name="Only",
                variable="disease",
                case_values=["case"],
                control_values=["control"],
                stratum="study",
            )
        ],
        permutations=99,
        concentration_permutations=99,
        crossfit_splits=1,
    )
    data = prepare(ps, pl)
    rd = save_run(tmp_path / "one", analyze_many(data, spec), data, spec)
    html = render_report(rd).read_text(encoding="utf-8")
    assert 'id="contrast-only"' in html and 'id="shared"' not in html
    assert json.loads((rd / "summary.json").read_text())["contrasts"]["Only"]
