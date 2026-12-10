"""Optional LLM narrative for one contrast, with deterministic fallback.

The Analyst predicts nothing and computes nothing: it rewrites numbers that MicroFlow already
produced.  It runs only if the ``anthropic`` SDK is installed and ``ANTHROPIC_API_KEY`` is set;
otherwise (and whenever a guardrail rejects the reply, the budget is too small, or the API
fails) the deterministic narrative of :mod:`microflow.report.narrative` is returned.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from microflow.analyst import guardrails as G
from microflow.report import narrative as N
from microflow.report.common import (
    as_run,
    contrast_context,
    direction_words,
    fmt_pp,
    is_num,
    resolve_contrast,
    run_clade_descriptions,
    strip_rank,
    with_readable,
)
from microflow.results import RunResult

__all__ = [
    "explain",
    "explain_detailed",
    "build_payload",
    "AnalystResult",
    "DEFAULT_MODEL",
    "estimate_cost",
]

DEFAULT_MODEL = "claude-sonnet-5-5"
# USD per million tokens (input, output); unknown models are priced at the most expensive tier.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (1.0, 5.0),
}
_FALLBACK_PRICE = (8.0, 40.0)
MAX_TOKENS = 700


@dataclass
class AnalystResult:
    text: str
    source: str  # "llm" | "cache" | "deterministic"
    reason: str = ""
    violations: list[str] = field(default_factory=list)
    model: str | None = None
    cost_usd: float | None = None


def _r(x: Any, sig: int = 4) -> Any:
    if not is_num(x):
        return None
    x = float(x)
    if x == 0:
        return 0.0
    return float(f"{x:.{sig}g}")


def build_payload(run: RunResult, contrast: str, *, n_clades: int = 8, n_taxa: int = 8) -> dict:
    """JSON-able facts for one contrast; the only numbers the Analyst may use."""
    name = resolve_contrast(run, contrast)
    s = run.summary["contrasts"][name]
    ctx = contrast_context(run.manifest, run.summary, name)
    edges, taxa, modules = (
        run.table(name, "edges"),
        run.table(name, "taxa"),
        run.table(name, "modules"),
    )
    q = pd.to_numeric(edges["q_bh"], errors="coerce")
    sig = edges[(q <= ctx.fdr) & edges["top_clade"].astype(bool)].sort_values(
        "kr_contribution", ascending=False
    )
    desc = run_clade_descriptions(run)
    edges = with_readable(edges, desc)
    sig = with_readable(sig, desc)
    clades = [
        {
            "clade": str(r["clade"]),
            "clade_readable": str(r["clade_readable"]),
            "direction": direction_words(r["flow"], ctx),
            "change": fmt_pp(r["flow"], unit=" percentage points") + ctx.per_unit,
            "q_bh": _r(r["q_bh"], 2),
            "n_tips": int(r["n_tips"]),
        }
        for _, r in sig.head(n_clades).iterrows()
    ]
    sel = taxa[taxa["treebh_selected"].astype(bool)] if "treebh_selected" in taxa else taxa.iloc[:0]
    tx = (
        [
            {
                "taxon": str(t["taxon"]),
                "taxon_readable": strip_rank(t["taxon"]),
                "rank": str(t["rank"]),
                "direction": direction_words(t["net_mass_change"], ctx),
                "net_change": fmt_pp(t["net_mass_change"], unit=" percentage points")
                + ctx.per_unit,
                "p": _r(t["p"], 2),
                "n_tips": int(t["n_tips"]),
            }
            for _, t in N.most_specific(sel).head(n_taxa).iterrows()
        ]
        if len(sel)
        else []
    )
    mods = [
        {
            "module": str(m["module"]),
            "net_change": fmt_pp(m["net_influx"], unit=" percentage points") + ctx.per_unit,
            "p": _r(m["p"], 2),
            "n_tips": int(m["n_tips"]),
        }
        for _, m in modules.iterrows()
    ]
    numbers = {
        k: _r(s.get(k))
        for k in (
            "p_omnibus",
            "kr_norm",
            "kr_norm_crossfit",
            "coherence",
            "coherence_ratio_N2",
            "coherence_p_N2",
            "coherence_p_calibrated",
            "coherence_ratio_noise_median",
            "concentration",
            "concentration_tau",
            "gini",
        )
        if s.get(k) is not None
    }
    numbers.update(
        {
            k: s.get(k)
            for k in ("n_samples", "n_strata", "permutations", "n_edges_q05", "n_taxa_treebh")
        }
    )
    numbers["n_branches_total"] = len(edges)
    numbers["fdr"] = ctx.fdr
    numbers["depth_profile"] = {k: _r(v, 3) for k, v in (s.get("depth_profile") or {}).items()}
    return {
        "contrast": name,
        "kind": ctx.kind,
        "variable": ctx.variable,
        "groups": ctx.groups_text,
        "stratified_by": ctx.stratum,
        "covariates": list(s.get("covariates") or []),
        "dropped_strata": [str(x) for x in (s.get("dropped_strata") or [])],
        "reference": N.reference_name(run.manifest.get("reference")),
        "numbers": numbers,
        "top_clades": clades,
        "treebh_taxa": tx,
        "modules": mods,
        "plain_summary": N.contrast_summary(s, edges, taxa, ctx=ctx, modules=modules),
        "caveats": N.caveats(run.summary, run.manifest),
    }


def _user_prompt(payload: dict) -> str:
    return (
        "Explain this MicroFlow contrast for a biologist, following the rules. JSON:\n"
        + json.dumps(payload, indent=1, ensure_ascii=False)
    )


def estimate_cost(model: str, system: str, user: str, max_tokens: int = MAX_TOKENS) -> float:
    """Upper-bound cost in USD (characters / 3 as a generous token count)."""
    pin, pout = PRICES.get(model, _FALLBACK_PRICE)
    tokens_in = (len(system) + len(user)) / 3.0
    return tokens_in * pin / 1e6 + max_tokens * pout / 1e6


def _client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None, "ANTHROPIC_API_KEY is not set"
    try:
        import anthropic
    except ImportError:
        return None, "the 'anthropic' package is not installed (pip install microflow[llm])"
    return anthropic.Anthropic(), ""


def _call_llm(client, model: str, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
    msg = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
    u = getattr(msg, "usage", None)
    usage = {
        "input_tokens": getattr(u, "input_tokens", None),
        "output_tokens": getattr(u, "output_tokens", None),
    }
    return text.strip(), usage


def explain_detailed(
    run_dir: str | Path | RunResult,
    contrast: str,
    *,
    model: str | None = None,
    budget_usd: float = 1.0,
    max_tokens: int = MAX_TOKENS,
    client=None,
    use_cache: bool = True,
) -> AnalystResult:
    """Like :func:`explain` but also reports where the text came from and why."""
    run = as_run(run_dir)
    name = resolve_contrast(run, contrast)
    payload = build_payload(run, name)
    fallback = " ".join(payload["plain_summary"])
    model = model or os.environ.get("MICROFLOW_ANALYST_MODEL") or DEFAULT_MODEL
    key = G.cache_key(payload, model)
    if use_cache:
        rec = G.cache_get(run.run_dir, key)
        if rec is not None:
            if rec.get("accepted"):
                return AnalystResult(
                    rec["text"],
                    "cache",
                    "cached reply that passed the guardrails",
                    [],
                    model,
                    rec.get("cost_usd"),
                )
            return AnalystResult(
                fallback,
                "deterministic",
                "a cached reply for this request failed the guardrails",
                list(rec.get("violations") or []),
                model,
            )
    if client is None:
        client, why = _client()
        if client is None:
            return AnalystResult(fallback, "deterministic", why, [], None)
    user = _user_prompt(payload)
    est = estimate_cost(model, G.SYSTEM_PROMPT, user, max_tokens)
    if est > budget_usd:
        return AnalystResult(
            fallback,
            "deterministic",
            f"estimated cost ${est:.3f} exceeds the budget ${budget_usd:.2f}",
            [],
            model,
        )
    try:
        text, usage = _call_llm(client, model, G.SYSTEM_PROMPT, user, max_tokens)
    except Exception as e:  # network, auth, rate limit: never retry here
        return AnalystResult(
            fallback, "deterministic", f"API call failed ({type(e).__name__})", [], model
        )
    pin, pout = PRICES.get(model, _FALLBACK_PRICE)
    cost = None
    if usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
        cost = usage["input_tokens"] * pin / 1e6 + usage["output_tokens"] * pout / 1e6
    verdict = G.check_output(text, payload)
    if use_cache:
        G.cache_put(
            run.run_dir,
            key,
            {
                "model": model,
                "contrast": name,
                "text": text,
                "accepted": verdict.ok,
                "violations": verdict.violations,
                "usage": usage,
                "cost_usd": cost,
            },
        )
    if verdict.ok:
        return AnalystResult(text, "llm", "passed the guardrails", [], model, cost)
    return AnalystResult(
        fallback,
        "deterministic",
        "the reply failed the guardrails",
        verdict.violations,
        model,
        cost,
    )


def explain(
    run_dir: str | Path | RunResult,
    contrast: str,
    *,
    model: str | None = None,
    budget_usd: float = 1.0,
) -> str:
    """Plain-language explanation of one contrast.

    Uses the Anthropic API only when the SDK is installed and ``ANTHROPIC_API_KEY`` is set, the
    estimated worst-case cost is within ``budget_usd``, and the reply passes the guardrails;
    otherwise returns the deterministic narrative.  Replies are cached by content hash in
    ``<run_dir>/.analyst_cache/``.
    """
    return explain_detailed(run_dir, contrast, model=model, budget_usd=budget_usd).text
