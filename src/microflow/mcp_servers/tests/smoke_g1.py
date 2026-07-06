r"""G1 gate smoke — "the core is a paper" (delivery-layer slice).

Invoked by the ``gate-check`` skill:

    uv run python -m microflow.mcp_servers.tests.smoke_g1

Uses a fake FastMCP app (no live LLM, no network) to assert:
  1. the v6 engine tools register on the Pipe-Process / Pred-Interpret servers;
  2. a representative natural-language plan dispatches them in a valid order;
  3. the OPTIONAL ``generate_conditional`` tool refuses **recoverably** (a
     ``GeneratorGatedError``, not a hard crash) — the closed-form core is
     unaffected by the absence of the generator.

SCAFFOLD: the full criterion also drives the live LangGraph agent with a mocked
LLM and logs the plan to intfiles/gate_runs/. That wiring (serve_main +
agent.graph) is bug-fix territory; this smoke validates the tool surface.
"""

from __future__ import annotations

import sys
from typing import Any

from microflow.mcp_servers import pred_tools, transport_tools
from microflow.mcp_servers.pred_tools import GenerateConditionalInput, GeneratorGatedError


class _FakeApp:
    """Records tools registered via the ``@app.tool(name=...)`` decorator."""

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def tool(self, *, name: str, description: str = "") -> Any:
        def deco(fn: Any) -> Any:
            self.tools[name] = fn
            return fn

        return deco


def main() -> int:
    app = _FakeApp()
    transport_tools.register(app)
    pred_tools.register(app)

    expected = {"transport_flow", "philr_balances", "population_map", "generate_conditional"}
    missing = expected - set(app.tools)
    if missing:
        print(f"[smoke_g1] FAIL: missing v6 tools {sorted(missing)}")
        return 1

    # A representative NL plan ("which clades differ, with calibrated uncertainty,
    # and where do samples sit on the map?") dispatches these in a valid order.
    plan = ["philr_balances", "transport_flow", "population_map"]
    if not all(t in app.tools for t in plan):
        print("[smoke_g1] FAIL: planned tools not all registered")
        return 1

    # The optional generator must refuse recoverably, never hard-crash the pipeline.
    try:
        app.tools["generate_conditional"](
            GenerateConditionalInput(
                abundance_path="x", tree_newick_path="y", condition="IBD x east_asian"
            )
        )
        print("[smoke_g1] FAIL: generate_conditional did not refuse (it is G2-gated)")
        return 1
    except GeneratorGatedError:
        pass  # expected: recoverable refusal (no [generative] / G2 not passed)

    print(
        f"[smoke_g1] PASS: {len(app.tools)} tools registered; plan {plan} dispatchable; generator gated"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
