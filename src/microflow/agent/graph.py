"""LangGraph graph factory for ``microflow analyze --use-graph``.

The graph mirrors FINAL_02 section 2.2's PLAN -> RETRIEVE -> QC ->
HARMONIZE -> EMBED -> PREDICT_SHAP -> ANALYST -> REPORT state machine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["build_graph"]

if TYPE_CHECKING:  # pragma: no cover
    from langgraph.graph.state import CompiledStateGraph


def build_graph() -> CompiledStateGraph:
    """Build the LangGraph ``StateGraph`` for the analyze pipeline.

    Raises:
        ImportError: ``langgraph`` is not installed. Install with
            ``uv pip install 'microflow[mcp]'`` (it ships in the ``mcp`` extras
            because LangGraph is also used by the MCP-server-mode path).
    """
    try:
        from langgraph.graph import StateGraph
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "microflow.agent.graph requires langgraph; "
            "install with `uv pip install 'microflow[mcp]'`."
        ) from exc

    from microflow.agent.nodes import (
        AnalystNode,
        AnalyzeState,
        ManifoldEmbedNode,
        PredictShapNode,
        QCValidateNode,
        ReadAbundanceNode,
        ReportNode,
    )

    graph = StateGraph(AnalyzeState)
    graph.add_node("read_abundance", ReadAbundanceNode)
    graph.add_node("qc_validate", QCValidateNode)
    graph.add_node("manifold_embed", ManifoldEmbedNode)
    graph.add_node("predict_shap", PredictShapNode)
    graph.add_node("analyst", AnalystNode)
    graph.add_node("report", ReportNode)

    graph.set_entry_point("read_abundance")
    graph.add_edge("read_abundance", "qc_validate")
    graph.add_edge("qc_validate", "manifold_embed")
    graph.add_edge("manifold_embed", "predict_shap")
    graph.add_edge("predict_shap", "analyst")
    graph.add_edge("analyst", "report")
    graph.set_finish_point("report")

    return graph.compile()
