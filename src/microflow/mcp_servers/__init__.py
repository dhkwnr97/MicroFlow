"""FastMCP server mode for ``microflow serve``.

Three sub-servers expose MicroFlow's processing spine as MCP tools:

* :mod:`pipe_process` - process_fastq, align_to_greengenes2.
* :mod:`embed` - embed_with_mgm.
* :mod:`pred_interpret` - predict, explain, narrate.

The entry point :func:`microflow.mcp_servers.serve_main.run_server` wires
the three sub-servers into a single FastMCP application.
"""

from __future__ import annotations

__all__: list[str] = []
