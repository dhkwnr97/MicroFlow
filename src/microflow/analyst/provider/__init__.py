"""LLM provider adapter for the Analyst.

Backed by ``pydantic_ai.Agent`` (one implementation, three providers).
The abstract :class:`AnalystProvider` is preserved as the boundary the
runner sees, but the concrete implementation is the single
:class:`PydanticAIAnalystProvider`.

Typical use::

    from microflow.config.secrets import load_dotenv_if_present
    from microflow.analyst.provider import get_provider

    load_dotenv_if_present()                          # reads ./.env
    provider = get_provider("auto")                   # picks based on which key is set
    # or explicit:
    provider = get_provider("gemini")                 # uses MICROFLOW_GEMINI_MODEL or default Gemini
    provider = get_provider("anthropic:claude-sonnet-4-6")  # explicit model string
"""

from __future__ import annotations

import os

from microflow.analyst.provider.base import (
    AnalystProvider,
    AnalystProviderResponse,
)
from microflow.analyst.provider.pydantic_agent import (
    PydanticAIAnalystProvider,
    _resolve_model_for_provider,
    select_default_provider,
)
from microflow.config.secrets import PROVIDER_TO_ENV_VAR

__all__ = [
    "AnalystProvider",
    "AnalystProviderResponse",
    "PydanticAIAnalystProvider",
    "get_provider",
    "select_default_provider",
]


_KNOWN_PROVIDERS: tuple[str, ...] = ("gemini", "anthropic", "openai")


def get_provider(name: str = "auto", **kwargs: object) -> AnalystProvider:
    """Resolve a provider name (or ``"auto"``) to a concrete provider.

    Args:
        name: One of:
            * ``"auto"`` -> :meth:`PydanticAIAnalystProvider.from_env`,
              which picks based on which API key is in the environment.
            * ``"anthropic"`` / ``"openai"`` / ``"gemini"`` -> the
              provider's default model.
            * A full pydantic_ai model string such as ``"openai:gpt-4o"``
              -> use that model verbatim.
        **kwargs: Forwarded to :class:`PydanticAIAnalystProvider`
            (currently ``temperature``).

    Raises:
        RuntimeError: ``name="auto"`` but no API key is set anywhere.
        ValueError: ``name`` is not a recognized short name or model string.
    """
    name_clean = name.strip()
    if name_clean.lower() == "auto":
        return PydanticAIAnalystProvider.from_env(**kwargs)  # type: ignore[arg-type]
    # Short alias.
    lower = name_clean.lower()
    if lower in _KNOWN_PROVIDERS:
        return PydanticAIAnalystProvider(
            _resolve_model_for_provider(lower),
            provider_id=lower,
            **kwargs,  # type: ignore[arg-type]
        )
    # Treat as a full model string if it looks like one.
    if ":" in name_clean:
        return PydanticAIAnalystProvider(name_clean, **kwargs)  # type: ignore[arg-type]
    raise ValueError(
        f"Unknown analyst provider name: {name!r}. Use 'auto', one of "
        f"{sorted(_KNOWN_PROVIDERS)}, or a full pydantic_ai model "
        f"string like 'openai:gpt-4o'."
    )
