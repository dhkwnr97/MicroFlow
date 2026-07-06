"""MicroFlow CLI entry point.

Subcommands::

    microflow init <name>                       - bootstrap a project.
    microflow validate --abundance --metadata   - schema-check inputs.
    microflow train  --abundance --metadata --target
    microflow analyze --abundance --metadata --target --output report.pdf
    microflow serve [--transport stdio|http|sse]
    microflow config set-key|get-key|list-keys|delete-key

This module is referenced by ``pyproject.toml::project.scripts.microflow``.
"""

from __future__ import annotations

import typer

from microflow.cli.analyze_cmd import analyze_cmd
from microflow.cli.config_cmd import app as config_app
from microflow.cli.init_cmd import init as init_cmd
from microflow.cli.serve_cmd import serve_cmd
from microflow.cli.train_cmd import train_cmd
from microflow.cli.validate_cmd import validate_cmd
from microflow.config.secrets import load_dotenv_if_present
from microflow.version import __version__

# Load .env once at CLI startup so every subcommand inherits the keys.
# This is the single behavior that makes the biologist UX work:
# `microflow analyze` Just Works after the user drops a .env file in
# the project root with ANTHROPIC_API_KEY=... (or OPENAI / GEMINI).
load_dotenv_if_present()

app = typer.Typer(
    help="MicroFlow: biologist-facing microbiome ML tool.",
    no_args_is_help=True,
)


@app.callback()
def _root(
    version: bool = typer.Option(False, "--version", help="Print version and exit."),
) -> None:
    if version:
        typer.echo(f"microflow {__version__}")
        raise typer.Exit()


app.command("init", help="Bootstrap a new MicroFlow project directory.")(init_cmd)
app.command("validate", help="Schema-check abundance + metadata inputs.")(validate_cmd)
app.command("train", help="Train the baseline classifier and save the artifacts.")(train_cmd)
app.command("analyze", help="Run the full pipeline and emit a PDF/HTML report.")(analyze_cmd)
app.command("serve", help="Expose MicroFlow as an MCP server.")(serve_cmd)
app.add_typer(config_app, name="config", help="Manage API keys and cache.")


if __name__ == "__main__":  # pragma: no cover
    app()
