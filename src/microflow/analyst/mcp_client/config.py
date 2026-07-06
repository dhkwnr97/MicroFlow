"""Parse the user-supplied ``microflow_mcp_config.json``.

Schema mirrors ``claude_desktop_config.json``::

    {
      "mcpServers": {
        "pubmed":     { "command": "uvx", "args": ["mcp-server-pubmed"],
                        "env":  { "PUBMED_API_KEY": "..." } },
        "filesystem": { "command": "npx", "args": ["-y",
                        "@modelcontextprotocol/server-filesystem", "./refs"] }
      }
    }

Empty / missing file => no external MCP servers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from pydantic import field_validator

from microflow.errors import DataSchemaError

__all__ = [
    "MCPClientConfig",
    "MCPServerSpec",
    "load_mcp_config",
]


class MCPServerSpec(BaseModel):
    """One entry under ``mcpServers``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    command: str = Field(..., min_length=1, description="Executable to launch.")
    args: tuple[str, ...] = Field(
        default=(),
        description="Argument list passed to the executable.",
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Environment variables for the spawned process.",
    )

    @field_validator("args", mode="before")
    @classmethod
    def _coerce_args(cls, v: object) -> tuple[str, ...]:
        """JSON arrays deserialise as list; normalise to tuple before strict check."""
        if isinstance(v, list):
            return tuple(v)
        return v  # type: ignore[return-value]


@dataclass(frozen=True)
class MCPClientConfig:
    """Result of :func:`load_mcp_config`.

    ``servers`` is empty if the user did not configure any external MCPs;
    that is the default and explicitly supported case.
    """

    servers: dict[str, MCPServerSpec] = field(default_factory=dict)
    source_path: Path | None = None

    @property
    def is_empty(self) -> bool:
        """Return whether the config declares zero external MCP servers."""
        return not self.servers


def load_mcp_config(path: str | Path | None) -> MCPClientConfig:
    """Load the JSON config file, returning an empty config if missing.

    Args:
        path: Path to ``microflow_mcp_config.json`` (or any other JSON
            file with the same schema). ``None`` returns an empty config.

    Returns:
        :class:`MCPClientConfig`. If the file is missing or empty, the
        returned config has no servers (a perfectly valid state).

    Raises:
        DataSchemaError: The JSON is malformed or the server schema fails.
    """
    if path is None:
        return MCPClientConfig()
    p = Path(path)
    if not p.exists():
        return MCPClientConfig(source_path=p)
    try:
        with p.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except json.JSONDecodeError as exc:
        raise DataSchemaError(f"MCP config {p} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise DataSchemaError(f"MCP config {p} must be a JSON object at top level.")
    servers_raw = raw.get("mcpServers", {})
    if not isinstance(servers_raw, dict):
        raise DataSchemaError(f"MCP config {p}: 'mcpServers' must be a JSON object.")
    servers: dict[str, MCPServerSpec] = {}
    for name, spec_raw in servers_raw.items():
        if not isinstance(spec_raw, dict):
            raise DataSchemaError(f"MCP config {p}: server {name!r} must be a JSON object.")
        try:
            servers[str(name)] = MCPServerSpec.model_validate(spec_raw)
        except Exception as exc:
            raise DataSchemaError(
                f"MCP config {p}: server {name!r} failed validation: {exc}"
            ) from exc
    return MCPClientConfig(servers=servers, source_path=p)
