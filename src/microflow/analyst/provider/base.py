"""Abstract :class:`AnalystProvider` and the canonical response shape."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "AnalystProvider",
    "AnalystProviderResponse",
]


@dataclass(frozen=True)
class AnalystProviderResponse:
    """Result of a single provider call.

    Attributes:
        parsed: Parsed JSON dict the runner will validate as a concept.
        model_name: Resolved model name (e.g., ``"claude-haiku-4-5"``).
        input_tokens: Token count of the input (for budget tracking).
        output_tokens: Token count of the output.
        raw_response: Provider-native raw object, retained for debugging.
            Treat as opaque; the runner only inspects ``parsed`` and the
            token counts.
    """

    parsed: dict[str, Any]
    model_name: str
    input_tokens: int
    output_tokens: int
    raw_response: object = field(default=None, repr=False)


class AnalystProvider(ABC):
    """Abstract LLM provider for the Analyst layer.

    Subclasses adapt a specific SDK (Anthropic, OpenAI, Gemini) to a
    common interface. The runner does not care which provider is in
    use - cache keys are computed over (prompt template version, input
    payload) so swapping providers does not re-burn tokens for the same
    input.
    """

    #: A short string identifying the provider. Used in cache provenance and
    #: budget tracking.
    provider_id: str = "abstract"

    @abstractmethod
    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        max_output_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> AnalystProviderResponse:
        """Run one structured-output completion.

        Args:
            system_prompt: System-level instructions.
            user_prompt: User-level prompt.
            json_schema: JSON schema describing the expected response.
                Providers that natively support schema-constrained
                decoding (Gemini, OpenAI) honor it; Anthropic uses it
                as a soft hint in the system prompt.
            max_output_tokens: Maximum tokens to generate.
            temperature: Sampling temperature. 0.0 (default) gives the
                most deterministic output - we want determinism for
                citation-grounded narratives.

        Returns:
            :class:`AnalystProviderResponse`.

        Raises:
            ValueError: Provider returned malformed JSON.
            Exception: SDK-specific errors propagate.
        """
