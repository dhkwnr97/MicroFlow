"""Optional LLM Analyst: plain-language explanation of a contrast, guarded and cached.

Falls back to the deterministic narrative whenever the API is unavailable or a guardrail fails.
"""

from microflow.analyst.llm import AnalystResult, build_payload, explain, explain_detailed

__all__ = ["explain", "explain_detailed", "build_payload", "AnalystResult"]
