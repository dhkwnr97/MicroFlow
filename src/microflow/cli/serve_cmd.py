"""`microflow serve` - expose MicroFlow as a FastMCP server.

Routes ``microflow.mcp_servers.serve_main`` for the actual transport
wiring (stdio / http / sse) - this CLI is just the parser.
"""

from __future__ import annotations

import typer

__all__ = ["serve_cmd"]


def serve_cmd(
    transport: str = typer.Option("stdio", "--transport", help="Transport: stdio | http | sse."),
    host: str = typer.Option("127.0.0.1", "--host", help="Listen address (http/sse only)."),
    port: int = typer.Option(8765, "--port", help="Listen port (http/sse only)."),
) -> None:
    """Launch the MicroFlow MCP server."""
    if transport not in {"stdio", "http", "sse"}:
        typer.secho(
            f"--transport must be one of stdio | http | sse, got {transport!r}.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)

    try:
        from microflow.mcp_servers.serve_main import run_server
    except ImportError as exc:
        typer.secho(
            f"FastMCP server runtime missing: {exc}. "
            "Install with `uv pip install 'microflow[mcp]'`.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1) from exc

    run_server(transport=transport, host=host, port=port)  # type: ignore[arg-type]
