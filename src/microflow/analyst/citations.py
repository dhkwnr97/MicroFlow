"""PMID format validation and citation invariant enforcement.

The Pydantic :class:`microflow.concepts.analyst.Citation` and
:class:`microflow.concepts.analyst.AnalystOutput` validators already
enforce the hard invariants (quote <= 15 words, one citation per PMID
across the whole output). The functions here are the *programmatic*
form that the runner uses to filter Analyst output BEFORE constructing
the Pydantic model - we want to drop offending citations rather than
fail the entire run.

Three guards:
    * :func:`validate_pmid_format` - PMID looks like a positive integer.
    * :func:`enforce_citation_quote_lengths` - drop quotes > 15 words.
    * :func:`enforce_unique_pmids` - keep first occurrence of each PMID.

Note: real PubMed PMID *resolution* (fetching the title to confirm the
PMID is not fabricated) is a separate concern handled by an opt-in
MCP server that the user registers in ``microflow_mcp_config.json``.
This module limits itself to format checks.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = [
    "enforce_citation_quote_lengths",
    "enforce_unique_pmids",
    "validate_pmid_format",
]


_MAX_QUOTE_WORDS: int = 15


def validate_pmid_format(pmid: object) -> int | None:
    """Return ``pmid`` as a positive int, or ``None`` if it does not parse.

    Accepts:
        * ``int`` directly.
        * ``str`` of digits (with optional leading whitespace).
        * Anything else: returns ``None``.

    Real PubMed PMIDs are 1-9 digits today but the format is open-ended,
    so we only require positive integer.
    """
    if isinstance(pmid, bool):
        return None  # bool is a subclass of int - reject explicitly.
    if isinstance(pmid, int):
        return pmid if pmid > 0 else None
    if isinstance(pmid, str) and pmid.strip().isdigit():
        n = int(pmid.strip())
        return n if n > 0 else None
    return None


def _word_count(s: str) -> int:
    return len([w for w in re.split(r"\s+", s.strip()) if w])


def enforce_citation_quote_lengths(
    citations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop the ``quote`` field from any citation whose quote exceeds 15 words.

    We *drop the quote* rather than dropping the entire citation - the
    citation still grounds the claim, just without a verbatim excerpt.
    """
    out: list[dict[str, Any]] = []
    for cite in citations:
        new_cite = dict(cite)
        quote = new_cite.get("quote")
        if isinstance(quote, str) and _word_count(quote) > _MAX_QUOTE_WORDS:
            new_cite["quote"] = None
        out.append(new_cite)
    return out


def enforce_unique_pmids(
    biomarker_interpretations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only the first occurrence of each PMID across all interpretations.

    Mutates a copy; the input is left unchanged.
    """
    seen: set[int] = set()
    out_interpretations: list[dict[str, Any]] = []
    for bi in biomarker_interpretations:
        kept_citations: list[dict[str, Any]] = []
        for cite in bi.get("citations", []):
            pmid = validate_pmid_format(cite.get("pmid"))
            if pmid is None or pmid in seen:
                continue
            seen.add(pmid)
            new_cite = dict(cite)
            new_cite["pmid"] = pmid
            kept_citations.append(new_cite)
        new_bi = dict(bi)
        new_bi["citations"] = kept_citations
        # Re-derive ``has_literature_support`` if we dropped all citations.
        if not kept_citations:
            new_bi["has_literature_support"] = False
        out_interpretations.append(new_bi)
    return out_interpretations
