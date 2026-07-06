r"""MCP-tool-using report composer (the agent that actually calls the user's MCPs).

``run_analyst`` produces *structured* biomarker interpretations but talks to the
model with no tools. This module adds the missing piece the user asked for: a
``pydantic_ai.Agent`` wired to **whatever MCP servers the user registered** in
``microflow_mcp_servers.json`` (e.g. ``simple-pubmed`` for literature concordance,
``tavily-remote-mcp`` for web/community context, ``sequential-thinking`` for deeper
reasoning), which then **composes the narrative report** by calling those tools.

Hard boundary (enforced in the system prompt): the agent treats every MicroFlow
number / clade / direction / metric as FIXED input. It may organize, contextualize,
and ground findings with tool calls, but must never recompute, alter, re-rank, or
contradict the engine's biology / math / statistics. Output is Markdown text; the
caller writes it under ``<run>/report/`` (the run's own artifacts are untouched).

Version-defensive: pydantic-ai's MCP surface has shifted across releases, so the
agent construction and the server-lifecycle context manager are tried in both the
modern (``toolsets=`` + ``async with agent:``) and older
(``mcp_servers=`` + ``agent.run_mcp_servers()``) forms.
"""

from __future__ import annotations

import asyncio
import shlex
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from microflow.analyst.mcp_client.config import MCPClientConfig


__all__ = ["REPORT_SYSTEM_PROMPT", "compose_report_sync", "mcp_servers_from_config"]


REPORT_SYSTEM_PROMPT = (
    "You are MicroFlow's report writer. You are given the FINAL, ALREADY-COMPUTED "
    "results of a microbiome transport-flow analysis (per-edge flow f_e on a "
    "phylogeny, FDR q-values, cross-study LOCO AUROC/AUPRC, PERMANOVA effect sizes). "
    "Your job is ONLY to assemble a clear, well-structured scientific report from "
    "this material.\n\n"
    "ABSOLUTE RULES:\n"
    "1. Treat every number, clade name, direction (up_in_case / up_in_control), "
    "q-value and metric as FIXED. Never recompute, re-rank, round differently, "
    "invert a direction, or contradict them. The biology, math and statistics are "
    "not yours to change.\n"
    "2. Use the available tools to GROUND and CONTEXTUALIZE only: look up literature "
    "concordance for the reported clades, fetch relevant web/community context, and "
    "reason step by step. Quote sources with identifiers (PMID / URL).\n"
    "3. Never invent a citation. If a tool returns nothing, say so. Reproduce no more "
    "than 15 consecutive words from any source.\n"
    "4. This is research-use-only; make no clinical or causal claims. The "
    "disease->health direction is a hypothesis / design target, not proof.\n\n"
    "Produce Markdown with sections: Headline; Key findings; Per-clade notes "
    "(with literature concordance + citations); External/web context; Caveats & "
    "limitations; Sources."
)


def mcp_servers_from_config(config: MCPClientConfig) -> list[Any]:
    r"""Build ``pydantic_ai.mcp.MCPToolset`` instances from the JSON config.

    Normalizes an entry whose whole launch line is packed into ``command`` with no
    ``args`` (e.g. the ``tavily-remote-mcp`` ``"npx -y mcp-remote https://..."``) by
    splitting it into ``command`` + ``args`` with :func:`shlex.split`.
    """
    from pydantic_ai.mcp import MCPServerStdio

    servers: list[Any] = []
    for name, spec in config.servers.items():
        command = spec.command
        args = list(spec.args)
        if not args and " " in command.strip():  # single-string launch line
            parts = shlex.split(command)
            command, args = parts[0], parts[1:]
        env = dict(spec.env) if spec.env else None
        servers.append(
            MCPServerStdio(command, args=args, env=env, timeout=30.0)
        )
    return servers


async def _run_with_servers(agent: Any, prompt: str, model_settings: dict[str, Any]) -> str:
    """Run the agent inside whichever MCP-server lifecycle the installed version uses."""
    run_mcp = getattr(agent, "run_mcp_servers", None)
    if callable(run_mcp):  # older pydantic-ai
        async with run_mcp():
            result = await agent.run(prompt, model_settings=model_settings)
    else:  # modern pydantic-ai: entering the agent starts its toolsets (MCP servers)
        async with agent:
            result = await agent.run(prompt, model_settings=model_settings)
    return str(result.output)


def compose_report_sync(
    *,
    model_string: str,
    config: MCPClientConfig,
    context_markdown: str,
    temperature: float = 0.0,
    max_output_tokens: int = 6000,
) -> str:
    r"""Compose a Markdown report, letting the model call the configured MCP tools.

    Args:
        model_string: pydantic_ai model string (e.g. ``"google-gla:gemini-2.5-flash-lite"``).
        config: parsed :class:`MCPClientConfig` (the user's registered servers).
        context_markdown: the fixed MicroFlow results, pre-formatted as Markdown.
        temperature / max_output_tokens: generation settings.

    Returns:
        The report Markdown produced by the agent.
    """
    from pydantic_ai import Agent

    servers = mcp_servers_from_config(config)
    # Modern pydantic-ai takes toolsets=[...]; older takes mcp_servers=[...].
    try:
        agent = Agent(model_string, toolsets=servers, system_prompt=REPORT_SYSTEM_PROMPT)
    except TypeError:
        agent = Agent(model_string, mcp_servers=servers, system_prompt=REPORT_SYSTEM_PROMPT)

    prompt = (
        "Write the MicroFlow report from the fixed results below. Call your tools to "
        "ground each top clade in the literature (and web/community context where "
        "useful) and to reason about coherence — but do not change any number or "
        "direction.\n\n===== MICROFLOW RESULTS (FIXED) =====\n" + context_markdown
    )
    model_settings = {"temperature": temperature, "max_tokens": max_output_tokens}
    return asyncio.run(_run_with_servers(agent, prompt, model_settings))
