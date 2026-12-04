"""Optional LangGraph adapter. Requires the [agent] extra."""
from typing import Any, Dict, TypedDict


class AdvisorState(TypedDict, total=False):
    base_path: str
    labels_path: str
    tau: float
    diagnostics: Dict[str, Any]
    recommendation: Dict[str, Any]
    answer: str


def _diagnose_node(state: AdvisorState) -> AdvisorState:
    from .tools import diagnose_path_tool
    state["diagnostics"] = diagnose_path_tool(
        state["base_path"], state["labels_path"]
    )
    return state


def _recommend_node(state: AdvisorState) -> AdvisorState:
    from .tools import recommend_tool
    state["recommendation"] = recommend_tool(
        state["diagnostics"], tau=state.get("tau", 0.10)
    )
    return state


def _explain_node(state: AdvisorState) -> AdvisorState:
    from .tools import explain_tool
    state["answer"] = explain_tool(state["recommendation"])
    return state


def build_graph():
    try:
        from langgraph.graph import StateGraph, END
    except ImportError as exc:
        raise ImportError(
            'Install the agent extra: pip install "avail-omics[advisor-agent]"'
        ) from exc

    g = StateGraph(AdvisorState)
    g.add_node("diagnose", _diagnose_node)
    g.add_node("recommend", _recommend_node)
    g.add_node("explain", _explain_node)
    g.set_entry_point("diagnose")
    g.add_edge("diagnose", "recommend")
    g.add_edge("recommend", "explain")
    g.add_edge("explain", END)
    return g.compile()


def run_advisor(base_path: str, labels_path: str, tau: float = 0.10) -> Dict[str, Any]:
    state: AdvisorState = {
        "base_path": base_path,
        "labels_path": labels_path,
        "tau": tau,
    }
    try:
        graph = build_graph()
        return graph.invoke(state)
    except ImportError:
        state = _diagnose_node(state)
        state = _recommend_node(state)
        state = _explain_node(state)
        return state
