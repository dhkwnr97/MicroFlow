"""Typer-based CLI subcommands.

The CLI is the only thing a non-programmer biologist interacts with.
Every error message must point at the offending input (file, column,
row) so biologists can fix their data without reading Python tracebacks.
"""

from __future__ import annotations

__all__: list[str] = []
