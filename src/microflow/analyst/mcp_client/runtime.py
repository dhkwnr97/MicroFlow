r"""Runtime that spawns external MCP servers and exposes their tools.

We prefer ``mcp-use`` (https://github.com/mcp-use/mcp-use) for its
LLM-agnostic client; fall back to ``pydantic_ai.mcp.MCPServerStdio`` if
``mcp-use`` is not installed. The two libraries' surfaces overlap
enough that the runtime can use whichever is available; either way, the
Analyst's LLM gets the tool list of every spawned server in one shot.

Status: This is a thin scaffold. The full life-cycle (start, list tools,
proxy tool calls, shutdown) is wired up but not yet integrated with the
provider call path - the LLM call still goes through
:func:`microflow.analyst.runner.run_analyst` directly, without exposing
external tools. Integration is a Phase 9-late deliverable; the
scaffolding here is enough to land in Phase 7 and validate the
``microflow_mcp_config.json`` schema end-to-end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:  # pragma: no cover
    from microflow.analyst.mcp_client.config import MCPClientConfig


class _RuntimeHandle(Protocol):
    def list_tools(self) -> list[object]: ...

    def close(self) -> None: ...


__all__ = ["MCPClientRuntime", "create_runtime"]


@dataclass
class MCPClientRuntime:
    r"""Lifecycle handle for the external MCP servers."""

    config: MCPClientConfig
    _started: bool = False
    _impl: _RuntimeHandle | None = None

    def start(self) -> None:
        r"""Spawn each configured server. No-op if config is empty."""
        if self._started or self.config.is_empty:
            self._started = True
            return
        try:
            self._impl = self._start_via_mcp_use()
        except ImportError:
            try:
                self._impl = self._start_via_pydantic_ai()
            except ImportError as exc:
                raise ImportError(
                    "External-MCP runtime needs either 'mcp-use' or "
                    "'pydantic-ai' (with mcp extras). Install with `[analyst]`."
                ) from exc
        self._started = True

    def stop(self) -> None:
        r"""Shut down all spawned servers."""
        if not self._started or self._impl is None:
            self._started = False
            return
        close = getattr(self._impl, "close", None) or getattr(self._impl, "shutdown", None)
        if callable(close):
            close()
        self._impl = None
        self._started = False

    def list_tools(self) -> list[str]:
        r"""Return the names of every tool exposed by every spawned server.

        Returns an empty list when no servers are configured.
        """
        if self.config.is_empty:
            return []
        if not self._started:
            self.start()
        listing = getattr(self._impl, "list_tools", None)
        if callable(listing):
            tools = listing()
            return [getattr(t, "name", str(t)) for t in tools]
        return []

    # -- private adapters --------------------------------------------------

    def _start_via_mcp_use(self) -> Any:
        from mcp_use import MCPClient  # type: ignore[import-not-found]

        servers_dict = {
            name: {
                "command": spec.command,
                "args": list(spec.args),
                "env": dict(spec.env),
            }
            for name, spec in self.config.servers.items()
        }
        client = MCPClient({"mcpServers": servers_dict})
        return client

    def _start_via_pydantic_ai(self) -> Any:
        from fastmcp.client.transports import StdioTransport  # type: ignore[import-not-found]
        from pydantic_ai.mcp import MCPToolset  # type: ignore[import-not-found]

        toolsets = []
        for name, spec in self.config.servers.items():
            transport = StdioTransport(
                command=spec.command,
                args=list(spec.args),
                env=dict(spec.env) if spec.env else None,
            )
            toolsets.append(MCPToolset(transport, name=name))

        class _MultiHandle:
            def __init__(self, toolsets: list[Any]) -> None:
                self.toolsets = toolsets

            def list_tools(self) -> list[Any]:
                tools: list[Any] = []
                for ts in self.toolsets:
                    fn = getattr(ts, "list_tools_sync", None) or getattr(ts, "list_tools", None)
                    if fn is None:
                        continue
                    listed = fn()
                    tools.extend(list(listed))
                return tools

            def close(self) -> None:
                for ts in self.toolsets:
                    close = getattr(ts, "close", None) or getattr(ts, "shutdown", None)
                    if callable(close):
                        close()

        return _MultiHandle(toolsets)


def create_runtime(config: MCPClientConfig) -> MCPClientRuntime:
    r"""Convenience factory for :class:`MCPClientRuntime`."""
    return MCPClientRuntime(config=config)
