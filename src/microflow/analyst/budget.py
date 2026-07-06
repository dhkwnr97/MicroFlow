"""Per-provider token budget tracking and ceiling enforcement.

The whole 9-month program operates under a $10 Anthropic ceiling. The
hook ``.claude/hooks/anthropic-budget.sh`` appends every call's cost to
``intfiles/api_budget.log``; this module is the in-process equivalent
that prevents individual Analyst runs from exceeding a configurable
per-run ceiling.

Approximate pricing as of 2026-05 (USD per million tokens, override at
construction time if rates change):

    Provider       | Input  | Output
    ---------------+--------+---------
    Anthropic      | $0.80  | $4.00   (haiku-4-5)
    Anthropic      | $3.00  | $15.00  (sonnet-4-6)
    OpenAI         | $0.15  | $0.60   (gpt-4o-mini)
    Gemini         | $0.075 | $0.30   (2.5-flash)

Numbers are rough; the budget tracker is meant as a guardrail, not an
accounting source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from microflow.errors import AnalystBudgetExceededError

__all__ = [
    "DEFAULT_BUDGET_CEILING_USD",
    "DEFAULT_PRICING",
    "AnalystBudgetTracker",
    "ProviderPricing",
]


DEFAULT_BUDGET_CEILING_USD: Final[float] = 1.0
"""Default per-run ceiling, well below the $10 program total."""


@dataclass(frozen=True)
class ProviderPricing:
    """Per-million-token pricing for one provider/model."""

    input_per_million: float
    output_per_million: float


DEFAULT_PRICING: Final[dict[tuple[str, str], ProviderPricing]] = {
    ("anthropic", "claude-haiku-4-5"): ProviderPricing(0.80, 4.00),
    ("anthropic", "claude-sonnet-4-6"): ProviderPricing(3.00, 15.00),
    ("anthropic", "claude-opus-4-7"): ProviderPricing(15.00, 75.00),
    ("openai", "gpt-4o-mini"): ProviderPricing(0.15, 0.60),
    ("openai", "gpt-4o"): ProviderPricing(2.50, 10.00),
    ("gemini", "gemini-2.5-flash"): ProviderPricing(0.075, 0.30),
    ("gemini", "gemini-2.5-pro"): ProviderPricing(1.25, 5.00),
}


@dataclass
class AnalystBudgetTracker:
    """Track cumulative cost across a sequence of provider calls.

    Mutable - this is one of the few non-frozen classes in the package.
    """

    ceiling_usd: float = DEFAULT_BUDGET_CEILING_USD
    pricing_overrides: dict[tuple[str, str], ProviderPricing] = field(default_factory=dict)
    cumulative_usd: float = 0.0
    n_calls: int = 0

    def cost_for_call(
        self,
        *,
        provider_id: str,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Estimated USD cost for one call."""
        key = (provider_id, model_name)
        pricing = self.pricing_overrides.get(key) or DEFAULT_PRICING.get(
            key,
            # Conservative fallback: 1 USD / 1M output tokens (typical low-end).
            ProviderPricing(input_per_million=1.0, output_per_million=4.0),
        )
        cost = (
            input_tokens * pricing.input_per_million + output_tokens * pricing.output_per_million
        ) / 1_000_000.0
        return cost

    def record(
        self,
        *,
        provider_id: str,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Record a call's cost; raise if the ceiling is exceeded.

        Returns the incremental cost of this call.
        """
        cost = self.cost_for_call(
            provider_id=provider_id,
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        prospective = self.cumulative_usd + cost
        if prospective > self.ceiling_usd:
            raise AnalystBudgetExceededError(
                "Analyst budget ceiling exceeded: "
                f"cumulative={self.cumulative_usd:.4f} USD + this_call={cost:.4f} USD "
                f"> ceiling={self.ceiling_usd:.4f} USD. Lower the ceiling, switch to a "
                "cheaper provider, or raise the ceiling explicitly."
            )
        self.cumulative_usd = prospective
        self.n_calls += 1
        return cost
