"""``microflow config`` subcommands - manage API keys and cache.

Two storage backends are supported:

* **``.env`` file (default)** - a plain ``KEY=value`` file at the project
  root, loaded automatically by ``python-dotenv`` on CLI startup. This
  is the path that biologist users see by default. Files are chmod-ed to
  ``0o600`` on POSIX to prevent other local users from reading them.
* **OS keyring** - macOS Keychain / Linux Secret Service / Windows
  Credential Store. Opt-in via ``--target keyring`` for users with stronger
  threat models.

Usage::

    microflow config set-key anthropic                          # writes to .env
    microflow config set-key openai --value sk-... --target env # explicit value + target
    microflow config set-key gemini --target keyring            # store in OS keyring
    microflow config get-key anthropic                          # report presence only
    microflow config list-keys
    microflow config delete-key anthropic --target both
"""

from __future__ import annotations

from typing import Final

import typer

from microflow.config.secrets import (
    PROVIDER_TO_ENV_VAR,
    delete_api_key,
    get_api_key,
    load_dotenv_if_present,
    set_api_key,
)

__all__ = ["app"]


_KNOWN_PROVIDERS: Final[tuple[str, ...]] = ("anthropic", "openai", "gemini", "huggingface")


app = typer.Typer(help="Manage MicroFlow's API keys and cache.")


@app.command("set-key")
def set_key(
    provider: str = typer.Argument(
        ...,
        help="Provider name (anthropic / openai / gemini / huggingface).",
    ),
    value: str | None = typer.Option(
        None,
        "--value",
        help="Key value. If omitted, prompted interactively (hidden input).",
    ),
    target: str = typer.Option(
        "env",
        "--target",
        help="'env' (writes ./.env, default biologist UX) or 'keyring' (OS keyring).",
    ),
) -> None:
    """Store an API key."""
    if provider.lower() not in _KNOWN_PROVIDERS:
        typer.secho(
            f"Warning: provider {provider!r} is not in the known list "
            f"{list(_KNOWN_PROVIDERS)}. Storing anyway.",
            fg=typer.colors.YELLOW,
        )
    target_clean = target.lower()
    if target_clean not in {"env", "keyring"}:
        typer.secho(
            f"--target must be 'env' or 'keyring', got {target!r}.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)

    if value is None:
        value = typer.prompt(f"Enter API key for {provider}", hide_input=True)

    try:
        set_api_key(provider, value, target=target_clean)  # type: ignore[arg-type]
    except ImportError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc

    if target_clean == "env":
        env_var = PROVIDER_TO_ENV_VAR.get(provider.lower(), provider.upper() + "_API_KEY")
        typer.secho(
            f"Wrote {env_var}=<{len(value)} chars> to ./.env (mode 0o600 on POSIX).",
            fg=typer.colors.GREEN,
        )
    else:
        typer.secho(f"Stored key for {provider} in OS keyring.", fg=typer.colors.GREEN)


@app.command("get-key")
def get_key(provider: str = typer.Argument(...)) -> None:
    """Report whether a key is stored for a provider (does NOT print the key)."""
    load_dotenv_if_present()
    val = get_api_key(provider)
    if val is None:
        typer.secho(f"No key stored for {provider}.", fg=typer.colors.YELLOW)
        raise typer.Exit(code=1)
    typer.secho(
        f"Key for {provider} is present (length {len(val)}).",
        fg=typer.colors.GREEN,
    )


@app.command("list-keys")
def list_keys() -> None:
    """List which known providers have stored keys (env or keyring)."""
    load_dotenv_if_present()
    typer.echo("Provider     Source")
    for prov in _KNOWN_PROVIDERS:
        val = get_api_key(prov)
        if val is None:
            typer.echo(f"  {prov:<11s} missing")
            continue
        env_var = PROVIDER_TO_ENV_VAR.get(prov)
        import os

        source = "env" if env_var and os.environ.get(env_var) else "keyring"
        typer.echo(f"  {prov:<11s} {source}")


@app.command("delete-key")
def delete_key(
    provider: str = typer.Argument(...),
    target: str = typer.Option(
        "both",
        "--target",
        help="'env', 'keyring', or 'both' (default).",
    ),
) -> None:
    """Remove a stored key from .env, keyring, or both."""
    target_clean = target.lower()
    if target_clean not in {"env", "keyring", "both"}:
        typer.secho(
            f"--target must be one of env/keyring/both, got {target!r}.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=2)
    delete_api_key(provider, target=target_clean)  # type: ignore[arg-type]
    typer.secho(f"Deleted key for {provider} from {target_clean}.", fg=typer.colors.GREEN)
