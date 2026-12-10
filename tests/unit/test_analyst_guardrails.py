"""Analyst guardrails and fallback logic, without calling the API."""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import pytest

from microflow.analyst import build_payload, explain, explain_detailed
from microflow.analyst import guardrails as G
from microflow.results import RunResult
from tests.fixtures import make_synthetic_run


def good_text(p: dict) -> str:
    """A compliant reply written only from numbers of the payload ``p``."""
    n = p["numbers"]
    c = p["top_clades"][0]
    return (
        f"Across {n['n_strata']} studies ({n['n_samples']} samples), the overall shift between cases and "
        f"controls is statistically clear (omnibus p = {n['p_omnibus']}). {n['n_edges_q05']} of "
        f"{n['n_branches_total']} branches changed at a 5% false discovery rate. The largest shift is "
        f"{c['clade_readable']}, with {c['direction'].replace('lower', 'lower relative abundance')} "
        f"({c['change']}, q = {c['q_bh']}). About {round(100 * n['coherence'])}% of the shift sits on internal "
        f"branches, and the size of the shift is {n['kr_norm']:.2g}. These are relative abundances and "
        "associations, not causation; the analysis was adjusted for age."
    )


@pytest.fixture(scope="module")
def base_run(tmp_path_factory):
    return make_synthetic_run(tmp_path_factory.mktemp("analyst") / "run")


@pytest.fixture
def run_dir(base_run, tmp_path):
    d = tmp_path / "run"
    shutil.copytree(base_run, d)
    return d


@pytest.fixture
def payload(base_run):
    return build_payload(RunResult.load(base_run), "Disease A")


@pytest.fixture
def GOOD(payload):
    return good_text(payload)


class FakeClient:
    def __init__(self, text: str, fail: bool = False):
        self.calls = 0
        self.text, self.fail = text, fail
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        assert kw["system"] == G.SYSTEM_PROMPT and kw["max_tokens"] > 0
        if self.fail:
            raise RuntimeError("network down")
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
        )


# ------------------------------------------------------------------ check_output
def test_good_text_passes(payload, GOOD):
    res = G.check_output(GOOD, payload)
    assert res.ok, res.violations


@pytest.mark.parametrize(
    "phrase",
    ["causes", "leads to", "drives", "results in", "caused", "is driven by", "is responsible for"],
)
def test_causal_phrases_rejected(payload, GOOD, phrase):
    res = G.check_output(GOOD + f" This clade {phrase} the disease.", payload)
    assert not res.ok and any("causal" in v for v in res.violations)


def test_invented_numbers_rejected(payload, GOOD):
    res = G.check_output(GOOD + " Cases had 3.7-fold more Streptococcus in 2019.", payload)
    assert not res.ok
    assert any("3.7" in v and "2019" in v for v in res.violations)


def test_rounding_percent_and_separators_accepted(payload):
    p = dict(payload, numbers=dict(payload["numbers"], n_samples=1835))
    txt = "The analysis used 1,835 samples; the FDR was 5% and coherence 0.77 (77%); p = 0.005."
    assert G.check_output(txt, p).ok
    assert not G.check_output("Coherence was 0.79.", p).ok  # wrong after rounding


def test_numbers_inside_taxon_names_ignored():
    p = {"top_clades": [{"clade": "g__CAG-110", "clade_readable": "CAG-110 (genus)", "q_bh": 0.01}]}
    assert G.check_output("CAG-110 (genus) is higher in cases (q = 0.01).", p).ok


def test_citations_urls_and_quotes_rejected(payload, GOOD):
    assert not G.check_output(GOOD + " See Smith et al.", payload).ok
    assert not G.check_output(GOOD + " https://example.org", payload).ok
    assert not G.check_output(GOOD + " PMID 12345.", payload).ok
    quote = "“" + " ".join(["word"] * 20) + "”"
    assert any("quotation" in v for v in G.check_output(GOOD + " " + quote, payload).violations)
    assert not G.check_output("", payload).ok


def test_extract_numbers_formats():
    vals = [t.value for t in G.extract_numbers("p = 1.2e-4, n = 1,835, change −15.4, 3 × 10^-2")]
    assert vals == pytest.approx([1.2e-4, 1835, -15.4, 0.03])


# ------------------------------------------------------------------ cache
def test_cache_roundtrip(tmp_path, payload):
    k1 = G.cache_key(payload, "model-a")
    assert k1 == G.cache_key(payload, "model-a") and k1 != G.cache_key(payload, "model-b")
    assert G.cache_get(tmp_path, k1) is None
    G.cache_put(tmp_path, k1, {"text": "x", "accepted": True})
    rec = G.cache_get(tmp_path, k1)
    assert rec["text"] == "x" and rec["accepted"] is True
    assert (tmp_path / G.CACHE_DIRNAME / f"{k1}.json").exists()


# ------------------------------------------------------------------ explain
def test_no_api_key_falls_back(run_dir, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    res = explain_detailed(run_dir, "Disease A")
    assert res.source == "deterministic" and "ANTHROPIC_API_KEY" in res.reason
    assert explain(run_dir, "Disease A") == res.text
    assert "omnibus permutation test" in res.text and "of any difference" in res.text


def test_accepted_reply_is_cached(run_dir, GOOD):
    client = FakeClient(GOOD)
    r1 = explain_detailed(run_dir, "Disease A", client=client)
    assert r1.source == "llm" and r1.text == GOOD and client.calls == 1 and r1.cost_usd > 0
    r2 = explain_detailed(run_dir, "Disease A", client=client)
    assert r2.source == "cache" and r2.text == GOOD and client.calls == 1


def test_rejected_reply_falls_back_and_is_not_retried(run_dir, GOOD):
    client = FakeClient(GOOD + " Streptococcus drives the disease.")
    r1 = explain_detailed(run_dir, "Disease A", client=client)
    assert r1.source == "deterministic" and r1.violations and client.calls == 1
    r2 = explain_detailed(run_dir, "Disease A", client=client)
    assert r2.source == "deterministic" and client.calls == 1  # cached verdict, no second API call


def test_budget_and_api_errors(run_dir, GOOD):
    client = FakeClient(GOOD)
    r = explain_detailed(run_dir, "Disease A", client=client, budget_usd=0.0)
    assert r.source == "deterministic" and "budget" in r.reason and client.calls == 0
    failing = FakeClient(GOOD, fail=True)
    r = explain_detailed(run_dir, "Disease A", client=failing)
    assert r.source == "deterministic" and "failed" in r.reason
    assert not (run_dir / G.CACHE_DIRNAME).exists()  # errors are not cached
