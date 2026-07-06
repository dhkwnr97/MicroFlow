"""LangGraph orchestration (opt-in via ``microflow analyze --use-graph``).

State machine: ``PLAN -> RETRIEVE_DATA -> QC_VALIDATE -> HARMONIZE ->
EMBED -> PREDICT_SHAP -> ANALYST -> REPORT``. The standalone analyze
command runs the same pipeline imperatively; the LangGraph path is
preserved here for the headline architecture diagram of Paper 1 and
for users who want to inject mid-pipeline tools.

Implementation status: scaffolded - the node functions are wired up to
the imperative implementations but the full LangGraph state-machine
binding is the last task of Phase 9. See ``graph.py`` for the
declaration; downstream consumers can import ``build_graph()`` and run
it once the LangGraph extras are installed.
"""

from __future__ import annotations

from microflow.agent.graph import build_graph
from microflow.agent.nodes import (
    AnalystNode,
    ManifoldEmbedNode,
    PredictShapNode,
    QCValidateNode,
    ReadAbundanceNode,
    ReportNode,
)

__all__ = [
    "AnalystNode",
    "ManifoldEmbedNode",
    "PredictShapNode",
    "QCValidateNode",
    "ReadAbundanceNode",
    "ReportNode",
    "build_graph",
]
