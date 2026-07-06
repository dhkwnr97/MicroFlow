"""FastMCP entry point for ``microflow serve``.

Registers every tool from the sub-modules onto a single FastMCP
application and runs it under the chosen transport (stdio / http / sse).
"""

from __future__ import annotations

from typing import Any, Literal

__all__ = ["build_app", "run_server"]


def build_app() -> Any:
    """Build the FastMCP application with every MicroFlow tool registered.

    Returns:
        A FastMCP application object.

    Raises:
        ImportError: ``fastmcp`` is not installed; install with `[mcp]`.
    """
    try:
        from fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.mcp_servers requires fastmcp; install with `[mcp]` extra."
        ) from exc

    app = FastMCP("microflow")

    from microflow.mcp_servers.db_cmd_hmp import register as _hmp_register
    from microflow.mcp_servers.db_gmrepo import register as _gmrepo_register
    from microflow.mcp_servers.db_harmonized16s import register as _hmc_register
    from microflow.mcp_servers.pipe_process import register as _pipe_register
    from microflow.mcp_servers.pred_interpret import register as _pred_register
    from microflow.mcp_servers.pred_tools import register as _pred_tools_register
    from microflow.mcp_servers.transport_tools import register as _transport_register

    # Retrieval layer (DB-*).
    _gmrepo_register(app)
    _hmc_register(app)
    _hmp_register(app)
    # Pipe-Process: FASTQ/Greengenes2 + the v6 closed-form transport engine + PhILR.
    _pipe_register(app)
    _transport_register(app)
    # Pred-Interpret: classifier + conformal (pred_interpret), and the v6 map +
    # G2-gated generator (pred_tools). The MGM ``embed`` server is removed at v6
    # (Finding 1 rejects foundation-model embedding).
    _pred_register(app)
    _pred_tools_register(app)

    return app


def run_server(
    *,
    transport: Literal["stdio", "http", "sse"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Run the FastMCP server under the chosen transport."""
    app = build_app()
    if transport == "stdio":
        app.run()  # FastMCP's default transport is stdio.
        return
    if transport == "http":
        app.run(transport="http", host=host, port=port)
        return
    if transport == "sse":
        app.run(transport="sse", host=host, port=port)
        return
    raise ValueError(f"Unknown transport: {transport!r}")
