"""External-MCP-server runtime for the Analyst.

The user can register external MCP servers (PubMed lookup, filesystem
access, ...) in a top-level ``microflow_mcp_config.json`` file. This
package loads that config and (lazily) spawns the registered servers
so the Analyst's LLM can call their tools at inference time.

Empty config => no external tools loaded => Analyst relies on
foundation-model knowledge only (the default behavior, by design).

Submodules:
    config:  Parse and validate ``microflow_mcp_config.json``.
    runtime: Spawn external MCP servers (mcp-use / pydantic-ai).
"""

from __future__ import annotations

from microflow.analyst.mcp_client.config import (
    MCPClientConfig,
    MCPServerSpec,
    load_mcp_config,
)
from microflow.analyst.mcp_client.runtime import (
    MCPClientRuntime,
    create_runtime,
)

__all__ = [
    "MCPClientConfig",
    "MCPClientRuntime",
    "MCPServerSpec",
    "create_runtime",
    "load_mcp_config",
]
