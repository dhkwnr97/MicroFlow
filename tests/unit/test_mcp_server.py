"""MCP server: tool registration and the tool functions on a synthetic run."""

from __future__ import annotations

import asyncio
import json

import pytest

from microflow.agent import server as S
from microflow.concepts.design import AnalysisSpec, ContrastSpec
from microflow.concepts.tools import RunRequest, RunSummary
from microflow.results import RunResult
from tests.fixtures import make_synthetic_run, synthetic_placement, synthetic_profiles

EXPECTED = {
    "mf_inspect_input",
    "mf_design_suggest",
    "mf_run_flow",
    "mf_summarize_run",
    "mf_top_clades",
    "mf_render_report",
    "mf_compare_atlas",
    "mf_explain",
}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return make_synthetic_run(tmp_path_factory.mktemp("mcp") / "run")


def test_build_server_lists_tools():
    pytest.importorskip("mcp")
    srv = S.build_server()
    tools = asyncio.run(srv.list_tools())
    names = {t.name for t in tools}
    assert names == EXPECTED
    for t in tools:
        desc = (t.description or "").lower()
        assert desc, t.name
    top = next(t for t in tools if t.name == "mf_top_clades")
    assert "relative" in top.description.lower() and "q" in top.description.lower()


def test_summarize_run_numbers_come_from_summary(run_dir):
    res = S.summarize_run(str(run_dir))
    summ = json.loads((run_dir / "summary.json").read_text())
    assert [c.name for c in res.contrasts] == list(summ["contrasts"])
    for c in res.contrasts:
        s = summ["contrasts"][c.name]
        assert c.p_omnibus == s["p_omnibus"]
        assert c.kr_norm == s["kr_norm"]
        assert c.n_edges_q05 == s["n_edges_q05"]
        assert c.coherence == s["coherence"]
        assert c.narrative
    assert res.n_samples_total == summ["n_samples_total"]
    assert res.shared_fraction_lp == summ["consensus_lp"]["shared_fraction"]
    assert res.caveats and "relative" in res.guidance.lower()


def test_top_clades_are_significant_and_sorted(run_dir):
    res = S.top_clades(str(run_dir), "Disease A", n=50)
    e = RunResult.load(run_dir).table("Disease A", "edges").set_index("edge")
    assert res.n_significant_top == int(((e.q_bh <= 0.05) & e.top_clade).sum())
    kr = [c.kr_contribution for c in res.clades]
    assert kr == sorted(kr, reverse=True)
    for c in res.clades:
        assert c.q_bh <= res.fdr
        assert c.flow == e.loc[c.edge, "flow"]
        assert c.direction == ("higher" if c.flow > 0 else "lower")
    assert len(S.top_clades(str(run_dir), "disease_a", n=1).clades) == 1  # slug / case-insensitive
    empty = S.top_clades(str(run_dir), "Age")
    assert empty.clades == [] and "No branch" in empty.note
    with pytest.raises(KeyError):
        S.top_clades(str(run_dir), "no such contrast")


def test_tools_through_the_server(run_dir):
    pytest.importorskip("mcp")
    srv = S.build_server()
    res = asyncio.run(srv.call_tool("mf_summarize_run", {"run_dir": str(run_dir)}))
    payload = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    assert payload["contrasts"][0]["name"] == "Disease A"
    res = asyncio.run(
        srv.call_tool("mf_top_clades", {"run_dir": str(run_dir), "contrast": "Disease A", "n": 2})
    )
    payload = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    assert len(payload["clades"]) == 2


def test_render_report_tool(run_dir):
    res = S.render_report(str(run_dir))
    assert res.report_path.endswith("report.html") and res.size_bytes > 0
    assert res.markdown_summary.startswith("# MicroFlow results")


def test_compare_atlas_without_atlas(run_dir, tmp_path):
    res = S.compare_atlas(str(run_dir), str(tmp_path / "no_atlas"))
    assert res.available is False and res.message


def test_explain_without_api_key_is_deterministic(run_dir, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    res = S.explain_contrast(str(run_dir), "Disease A")
    assert res.source == "deterministic" and "p = " in res.text


def test_inspect_and_design_fallbacks(tmp_path):
    md = tmp_path / "meta.csv"
    md.write_text(
        "sample,study,disease,age\nS1,A,CRC,50\nS2,A,control,60\nS3,B,CRC,55\nS4,B,control,40\n"
    )
    basic = S._basic_inspect(md)
    assert basic.format == "csv" and basic.n_rows == 4 and basic.columns[:2] == ["sample", "study"]
    assert S._basic_inspect(tmp_path / "missing.tsv").exists is False
    d = S._fallback_design(str(md), str(md))
    assert "study" in d.candidate_strata
    assert d.spec is not None and d.contrasts[0].case_values == ["CRC"]
    assert d.contrasts[0].control_values == ["control"] and d.contrasts[0].stratum == "study"
    # the public tools work whichever detector / wizard is installed
    assert S.inspect_input(str(md)).exists


def test_run_flow_end_to_end(monkeypatch, tmp_path):
    from microflow import api

    pl = synthetic_placement()
    ps = synthetic_profiles(pl)
    monkeypatch.setattr(api, "read_profiles", lambda *a, **k: ps)
    monkeypatch.setattr(api, "load_reference", lambda *a, **k: None)
    monkeypatch.setattr(api, "place", lambda prof, ref, **k: pl)
    prof = tmp_path / "profiles.tsv"
    prof.write_text("feature\tS0\nt0\t1\n")
    spec = AnalysisSpec(
        contrasts=[
            ContrastSpec(
                name="CRC",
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
    req = RunRequest(profile_path=str(prof), out_dir=str(tmp_path / "run"), spec=spec)
    res = S.run_flow(req)
    assert isinstance(res, RunSummary) and res.contrasts[0].name == "CRC"
    assert res.report_path and (tmp_path / "run" / "report.html").exists()
    man = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert man["inputs"]["profile"]["sha256"]
    with pytest.raises(ValueError):
        S.run_flow(req)  # never overwrite an existing run
