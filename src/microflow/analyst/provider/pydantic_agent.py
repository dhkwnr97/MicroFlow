r"""Single :class:`AnalystProvider` backed by ``pydantic_ai.Agent``.

Replaces the earlier per-SDK shims (Anthropic / OpenAI / Gemini) with one
implementation that talks to all three through ``pydantic_ai``'s model
string dispatch:

    * ``'google-gla:gemini-3.0-flash'`` (v5 default; cheapest)
    * ``'anthropic:claude-sonnet-4-6'`` (v5 fallback 1)
    * ``'openai:gpt-4o'`` (v5 fallback 2)

``pydantic_ai`` reads ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY`` /
``GEMINI_API_KEY`` from the environment, which means our ``.env`` loader
(``microflow.config.secrets.load_dotenv_if_present``) is the only setup
the biologist needs - no glue code.

The provider intentionally uses ``output_type=str`` and parses JSON on
our side, because:
    * Each of the three Analyst steps emits a *different* JSON shape; a
      single typed ``output_type`` would not capture all three.
    * Keeping the parsing here preserves the existing 3-step runner.py
      orchestration unchanged.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

load_dotenv()

from microflow.analyst.config import MAX_TOKENS
from microflow.analyst.provider.base import AnalystProvider, AnalystProviderResponse
from microflow.config.secrets import PROVIDER_TO_ENV_VAR

if TYPE_CHECKING:
    from pydantic_ai import Agent  # noqa: F401

__all__ = [
    "PydanticAIAnalystProvider",
    "select_default_provider",
]


# Default model per provider (matches v5_05:283; cost-first ordering).
_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "google-gla:gemini-2.5-flash-lite",
    "anthropic": "anthropic:claude-sonnet-4-6",
    "openai": "openai:gpt-4o",
}

_ENV_MODEL_OVERRIDES: dict[str, str] = {
    "gemini": "MICROFLOW_GEMINI_MODEL",
    "anthropic": "MICROFLOW_ANTHROPIC_MODEL",
    "openai": "MICROFLOW_OPENAI_MODEL",
}


def _normalize_model_string(provider: str, raw_model: str) -> str:
    """Convert provider-native model names to pydantic_ai model strings."""
    raw_model = raw_model.strip()
    if ":" in raw_model:
        return raw_model
    if provider == "gemini":
        return f"google-gla:{raw_model}"
    if provider == "anthropic":
        return f"anthropic:{raw_model}"
    if provider == "openai":
        return f"openai:{raw_model}"
    return raw_model


def _resolve_model_for_provider(provider: str) -> str:
    """Resolve Analyst model from MICROFLOW_*_MODEL env override or default."""
    env_key = _ENV_MODEL_OVERRIDES.get(provider)
    if env_key:
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return _normalize_model_string(provider, raw)
    return _DEFAULT_MODELS[provider]


# Preference order when auto-selecting from available env keys.
# v5_05 lines 189-290: cost-first chain Gemini > Claude > ChatGPT.
_PREFERENCE_ORDER: tuple[str, ...] = ("gemini", "anthropic", "openai")


def select_default_provider() -> tuple[str, str] | None:
    """Pick the first provider whose API key is present in the environment.

    Returns:
        Tuple ``(provider_id, model_string)`` or ``None`` if no key is set.
    """
    for provider in _PREFERENCE_ORDER:
        env_var = PROVIDER_TO_ENV_VAR.get(provider)
        if env_var and os.environ.get(env_var):
            return provider, _resolve_model_for_provider(provider)
    return None


# Greedy JSON-object extractor. Some LLMs wrap JSON in ```json fences; the
# regex below strips a fenced block first, then parses. Falls back to the
# whole string. Order matters - try fenced block first.
def _strip_markdown_fence(text: str) -> str:
    """Remove a surrounding markdown code fence if the whole response is fenced."""
    s = text.strip()

    if not s.startswith("```"):
        return s

    lines = s.splitlines()

    # Drop opening fence: ``` or ```json
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]

    # Drop closing fence if present.
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


def _first_balanced_json_object(text: str) -> str:
    """Return the first balanced JSON object substring from text."""
    s = text.strip()
    depth = 0
    start: int | None = None
    in_string = False
    escape_next = False

    for i, ch in enumerate(s):
        if escape_next:
            escape_next = False
            continue

        if ch == "\\" and in_string:
            escape_next = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
            continue

        if ch == "}":
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start is not None:
                return s[start : i + 1]

    raise ValueError("No balanced JSON object found in LLM response.")


def _extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object from an LLM response.

    Handles:
    - raw JSON
    - ```json fenced JSON
    - prose before/after JSON
    """
    stripped = _strip_markdown_fence(text)

    try:
        candidate = _first_balanced_json_object(stripped)
        result = json.loads(candidate)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            "PydanticAIAnalystProvider: failed to parse JSON from LLM response. "
            f"Error: {exc}. First 200 chars: {text[:200]!r}"
        ) from exc

    if not isinstance(result, dict):
        raise ValueError(
            f"PydanticAIAnalystProvider: expected JSON object, got {type(result).__name__}."
        )

    return result


class PydanticAIAnalystProvider(AnalystProvider):
    """Thin wrapper around ``pydantic_ai.Agent`` to satisfy AnalystProvider.

    Constructed either with an explicit model string (``"anthropic:claude-haiku-4-5"``)
    or via :func:`from_env` which auto-selects based on which API key is
    set in the environment (after the ``.env`` loader has run).
    """

    def __init__(
        self,
        model_string: str,
        *,
        provider_id: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        try:
            from pydantic_ai import Agent
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "PydanticAIAnalystProvider requires pydantic-ai; install with "
                "`uv sync --extra analyst`."
            ) from exc

        self._model_string = model_string
        # The model_string format is "<provider>:<model_name>". Infer provider
        # from the prefix when caller did not pass one.
        if provider_id is None:
            head = model_string.split(":", 1)[0]
            self.provider_id = head.replace("google-gla", "gemini").replace(
                "google-vertex", "gemini"
            )
        else:
            self.provider_id = provider_id
        self._temperature = temperature
        # We re-instantiate the Agent per call so we can swap system_prompt
        # cleanly; pydantic_ai's Agent is lightweight and stateless, so this
        # is fine.
        self._Agent = Agent
        self.model_name = model_string.split(":", 1)[-1]

    @classmethod
    def from_env(cls, *, temperature: float = 0.0) -> PydanticAIAnalystProvider:
        """Pick a provider based on which API key is set in the environment.

        Raises:
            RuntimeError: No API key found for any supported provider.
        """
        chosen = select_default_provider()
        if chosen is None:
            raise RuntimeError(
                "No LLM API key found. Set one of ANTHROPIC_API_KEY, "
                "OPENAI_API_KEY, GEMINI_API_KEY (in .env or environment), "
                "or use `microflow config set-key <provider>`."
            )
        provider, model_string = chosen
        return cls(model_string, provider_id=provider, temperature=temperature)

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        max_output_tokens: int = MAX_TOKENS,
        temperature: float | None = None,
    ) -> AnalystProviderResponse:
        """Run one structured-output completion via pydantic_ai.

        Returns the parsed JSON dict in :attr:`AnalystProviderResponse.parsed`.
        """
        # Augment the system prompt with a hard JSON-only directive plus an
        # optional schema hint. pydantic_ai's Agent does not auto-enforce a
        # JSON-output decoding strategy when ``output_type=str``; this is the
        # belt that complements the braces extractor's suspenders.
        schema_hint = ""
        if json_schema is not None:
            schema_hint = (
                "\nYour response MUST be valid JSON matching this schema "
                "(JSON only, no prose, no code fences):\n"
                f"{json.dumps(json_schema, indent=2)}\n"
            )
        else:
            schema_hint = "\nYour response MUST be a single JSON object (no prose, no code fences)."

        augmented = (system_prompt.rstrip() + "\n\n" + schema_hint).strip()

        agent = self._Agent(self._model_string, output_type=str, instructions=augmented)
        model_settings: dict[str, Any] = {
            "temperature": self._temperature if temperature is None else temperature,
            "max_tokens": max_output_tokens,
        }
        # Thinking policy: "auto" — do not inject google_thinking_config; let
        # the model use its built-in default. Safe for gemini-2.5-flash-lite
        # (thinking off by default). If a future env override switches to a
        # model where thinking is default-on, expect occasional mid-JSON
        # truncation when max_tokens is tight.
        result = agent.run_sync(user_prompt, model_settings=model_settings)
        text = str(result.output)
        parsed = _extract_json(text)

        usage = result.usage
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)

        return AnalystProviderResponse(
            parsed=parsed,
            model_name=self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw_response=result,
        )
