"""API-key resolution with `.env` first, OS keyring as fallback.

The biologist UX assumption: most users will drop a ``.env`` file in
their project root with one or more of::

    ANTHROPIC_API_KEY=sk-ant-...
    OPENAI_API_KEY=sk-...
    GEMINI_API_KEY=...

That maps 1-to-1 to the environment variables ``pydantic_ai`` already
reads, so there is no glue code to write - we simply load the file and
let pydantic_ai inherit the environment.

Security-conscious users can store keys in the OS keyring instead via
``microflow config set-key <provider> --target keyring``. We probe the
keyring transparently when the env var is absent.

Resolution order (first hit wins):
    1. Process environment variable (already loaded from ``.env`` if
       :func:`load_dotenv_if_present` was called).
    2. OS keyring under the service id ``"microflow:<provider>"``.

Functions:
    * :func:`load_dotenv_if_present` -> bool. Called once at process
      startup (CLI does this in ``microflow/__main__.py``).
    * :func:`get_api_key`, :func:`set_api_key`, :func:`delete_api_key`.
    * :func:`write_env_key` - low-level helper to update a ``.env`` file
      preserving comments and other keys.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Final, Literal

__all__ = [
    "DEFAULT_DOTENV_PATH",
    "PROVIDER_TO_ENV_VAR",
    "delete_api_key",
    "get_api_key",
    "load_dotenv_if_present",
    "set_api_key",
    "write_env_key",
]


_SERVICE_PREFIX: Final[str] = "microflow"

#: Canonical env-var names. These match the names ``pydantic_ai`` reads, so
#: setting them is sufficient to make the Analyst layer pick up the key
#: without any extra wiring.
PROVIDER_TO_ENV_VAR: Final[dict[str, str]] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GEMINI_API_KEY",
    "huggingface": "HF_TOKEN",
}

DEFAULT_DOTENV_PATH: Final[Path] = Path(".env")

KeyStoreTarget = Literal["env", "keyring"]


def _service_name(provider: str) -> str:
    return f"{_SERVICE_PREFIX}:{provider.lower()}"


def _try_keyring() -> object | None:
    try:
        import keyring

        return keyring
    except ImportError:
        return None


def load_dotenv_if_present(path: str | Path | None = None) -> bool:
    """Load a ``.env`` file into ``os.environ`` if it exists.

    Does NOT overwrite already-set environment variables (so a key
    exported in the user's shell takes precedence over the file).

    Args:
        path: Path to the ``.env`` file. ``None`` -> ``./.env``.

    Returns:
        True if a file was found and loaded; False if no file existed.
    """
    target = Path(path) if path is not None else DEFAULT_DOTENV_PATH
    if not target.exists():
        return False
    try:
        from dotenv import load_dotenv  # type: ignore[import-untyped]
    except ImportError:  # pragma: no cover
        return False
    load_dotenv(dotenv_path=target, override=False)
    return True


def get_api_key(provider: str) -> str | None:
    """Resolve a key for ``provider`` from env or keyring.

    Args:
        provider: ``"anthropic"`` / ``"openai"`` / ``"gemini"`` /
            ``"huggingface"`` (case-insensitive).

    Returns:
        The key string, or ``None`` if not found in either store.
    """
    env_var = PROVIDER_TO_ENV_VAR.get(provider.lower())
    if env_var:
        val = os.environ.get(env_var)
        if val:
            return val
    keyring = _try_keyring()
    if keyring is not None:
        val = keyring.get_password(_service_name(provider), "default")  # type: ignore[attr-defined]
        if val:
            return str(val)
    return None


def write_env_key(
    provider: str,
    key: str,
    *,
    path: str | Path | None = None,
) -> Path:
    """Write or update ``<ENV_VAR>=<key>`` in a ``.env`` file.

    Preserves comments and other keys. Creates the file if missing.
    Sets file mode to 0o600 on POSIX so other local users cannot read it.

    Args:
        provider: Provider name (mapped to env var via :data:`PROVIDER_TO_ENV_VAR`).
        key: The API key string.
        path: Path to the ``.env`` file. ``None`` -> ``./.env``.

    Returns:
        The path that was written.
    """
    env_var = PROVIDER_TO_ENV_VAR.get(provider.lower())
    if env_var is None:
        raise ValueError(
            f"Unknown provider {provider!r}; expected one of {sorted(PROVIDER_TO_ENV_VAR)}."
        )
    target = Path(path) if path is not None else DEFAULT_DOTENV_PATH

    lines: list[str] = []
    if target.exists():
        lines = target.read_text(encoding="utf-8").splitlines()

    updated = False
    new_line = f"{env_var}={key}"
    for i, line in enumerate(lines):
        # Only match the exact KEY=... form; ignore commented or unrelated lines.
        if line.startswith(f"{env_var}=") and not line.lstrip().startswith("#"):
            lines[i] = new_line
            updated = True
            break
    if not updated:
        # Preserve trailing newline conventions.
        if lines and lines[-1] != "":
            lines.append("")
        lines.append(new_line)

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        target.chmod(stat.S_IRUSR | stat.S_IWUSR)  # 0o600 - POSIX only; harmless on Windows.
    except OSError:
        pass
    # Reflect the new value in the running process too so the same shell
    # session can use it without restarting.
    os.environ[env_var] = key
    return target


def set_api_key(
    provider: str,
    key: str,
    *,
    target: KeyStoreTarget = "env",
    env_path: str | Path | None = None,
) -> None:
    """Store an API key.

    Args:
        provider: Provider name.
        key: The key string.
        target: ``"env"`` -> append/update ``./.env`` (the default; matches
            the biologist UX). ``"keyring"`` -> OS keyring (more secure;
            requires the ``keyring`` package).
        env_path: Override the ``.env`` location (only used when
            ``target="env"``).

    Raises:
        ImportError: ``target="keyring"`` but the ``keyring`` package is
            not installed.
    """
    if target == "env":
        write_env_key(provider, key, path=env_path)
        return
    keyring = _try_keyring()
    if keyring is None:
        raise ImportError("keyring is not installed; cannot store API keys.")
    keyring.set_password(_service_name(provider), "default", key)  # type: ignore[attr-defined]


def delete_api_key(
    provider: str,
    *,
    target: KeyStoreTarget | Literal["both"] = "both",
    env_path: str | Path | None = None,
) -> None:
    """Remove a stored API key (no-op if absent).

    Args:
        provider: Provider name.
        target: ``"env"`` removes the line from ``./.env``;
            ``"keyring"`` clears the keyring entry; ``"both"`` (default)
            does both.
        env_path: Override ``.env`` location.
    """
    if target in {"env", "both"}:
        env_var = PROVIDER_TO_ENV_VAR.get(provider.lower())
        path = Path(env_path) if env_path is not None else DEFAULT_DOTENV_PATH
        if env_var and path.exists():
            kept = [
                ln
                for ln in path.read_text(encoding="utf-8").splitlines()
                if not ln.startswith(f"{env_var}=") or ln.lstrip().startswith("#")
            ]
            path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
            os.environ.pop(env_var, None)
    if target in {"keyring", "both"}:
        keyring = _try_keyring()
        if keyring is None:
            return
        try:
            keyring.delete_password(_service_name(provider), "default")  # type: ignore[attr-defined]
        except Exception:
            pass
