"""Multi-provider LLM-as-Analyst layer.

The Analyst converts a quantitative pipeline run (predictions, SHAP
attributions, conformal sets, fairness audit) into a structured,
citation-grounded narrative. Provider-agnostic at the Pydantic schema
level - swapping Anthropic for OpenAI or Gemini does NOT re-burn cached
tokens because the cache key is content-hashed over (prompt template
version, input payload).

Submodules:
    provider:   :class:`AnalystProvider` abstract + concrete adapters.
    prompts:    Three-step prompt template (Identification ->
                Reconciliation -> Caveats).
    runner:     Orchestrates the three-step call cycle.
    cache:      Content-hashed cache (provider-agnostic key).
    citations:  PMID resolver + 15-word quote validator.
    budget:     Per-provider token budget tracking and ceiling enforcement.
    mcp_client: External MCP server runtime - lets the Analyst consume
                user-registered MCP tools (PubMed, filesystem, ...).
"""

from __future__ import annotations

from microflow.analyst.budget import (
    DEFAULT_BUDGET_CEILING_USD,
    AnalystBudgetTracker,
)
from microflow.analyst.cache import AnalystCache
from microflow.analyst.citations import (
    enforce_citation_quote_lengths,
    enforce_unique_pmids,
    validate_pmid_format,
)
from microflow.analyst.prompts import (
    DEFAULT_PROMPT_TEMPLATE_VERSION,
    build_caveats_prompt,
    build_identification_prompt,
    build_reconciliation_prompt,
)
from microflow.analyst.runner import run_analyst

__all__ = [
    "DEFAULT_BUDGET_CEILING_USD",
    "DEFAULT_PROMPT_TEMPLATE_VERSION",
    "AnalystBudgetTracker",
    "AnalystCache",
    "build_caveats_prompt",
    "build_identification_prompt",
    "build_reconciliation_prompt",
    "enforce_citation_quote_lengths",
    "enforce_unique_pmids",
    "run_analyst",
    "validate_pmid_format",
]
