"""`microflow init` - bootstrap a new project directory."""

from __future__ import annotations

from pathlib import Path

import typer

__all__ = ["init"]


_GITIGNORE = """\
artifacts/
runs/
checkpoints/
*.pdf
*.html
.env
.env.local
"""


_DOTENV_EXAMPLE = """\
# MicroFlow API keys. Set ONE (or more) of the following.
# `microflow analyze` auto-detects which provider to use based on
# whichever key is present. Recommended: Anthropic claude-haiku-4-5
# (cheapest path that still satisfies the copyright validators).
#
# To populate from the CLI instead of editing by hand:
#     microflow config set-key anthropic
# That command writes to .env with chmod 0o600 on POSIX.

ANTHROPIC_API_KEY=
# OPENAI_API_KEY=
# GEMINI_API_KEY=
"""


_README = """\
# {name}

MicroFlow project. Place your inputs at the project root:

* `abundance.csv`  - wide-format counts (sample_id + feature columns) or long
  (sample_id, feature_id, count). MicroFlow auto-detects the layout.
* `metadata.csv`   - per-sample metadata including the target column (e.g.
  `Disease`) and any optional columns (`Country`, `Age`, `Sex`, `BMI`, `Cohort`).
* `microflow_mcp_config.json`  - optional. If empty / missing, the Analyst
  uses foundation-model knowledge only. Populate with the same schema as
  `claude_desktop_config.json` to register external MCP servers
  (PubMed, filesystem, ...).

Suggested workflow:

```bash
microflow config set-key anthropic
microflow validate --abundance abundance.csv --metadata metadata.csv
microflow analyze --abundance abundance.csv --metadata metadata.csv \\
    --target Disease --output report.pdf
```
"""


_EMPTY_MCP_CONFIG = '{\n  "mcpServers": {}\n}\n'


def init(
    name: str = typer.Argument(..., help="Project directory name."),
    parent: Path = typer.Option(
        Path("."),
        "--parent",
        "-p",
        help="Parent directory where the project will be created.",
    ),
) -> None:
    """Create a MicroFlow project scaffold."""
    root = parent.expanduser().resolve() / name
    if root.exists():
        typer.secho(
            f"Directory {root} already exists. Refusing to overwrite.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)
    root.mkdir(parents=True)

    (root / ".gitignore").write_text(_GITIGNORE, encoding="utf-8")
    (root / "README.md").write_text(_README.format(name=name), encoding="utf-8")
    (root / "microflow_mcp_config.json").write_text(_EMPTY_MCP_CONFIG, encoding="utf-8")
    (root / ".env.example").write_text(_DOTENV_EXAMPLE, encoding="utf-8")
    (root / "artifacts").mkdir()

    typer.secho(f"Created project at {root}", fg=typer.colors.GREEN)
    typer.echo("Next steps:")
    typer.echo(f"  cd {name}")
    typer.echo("  cp .env.example .env                   # then edit to add your key")
    typer.echo("  # or interactive: microflow config set-key anthropic")
    typer.echo("  # drop abundance.csv + metadata.csv into this directory ...")
    typer.echo("  microflow validate --abundance abundance.csv --metadata metadata.csv")
    typer.echo("  microflow analyze --abundance abundance.csv --metadata metadata.csv \\")
    typer.echo("      --target Disease --output report.pdf")
