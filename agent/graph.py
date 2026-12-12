"""The agent as an explicit LangGraph StateGraph.

    START -> intake --(clear?)--> plan -> approve_plan --> fetch ...
                 \\                                  \\
                  no -> clarify (pause) -> intake     cancelled -> END

Routing decisions live in small functions next to their nodes, so each edge
can be read and tested on its own.
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent import schemas
from agent.nodes.intake import clarify_node, intake_node, route_after_intake
from agent.nodes.plan import approve_plan_node, plan_node, route_after_approval
from agent.state import ScoutState


def checkpoint_serializer() -> JsonPlusSerializer:
    """Serializer that may rebuild our own state types, and nothing else unexpected."""
    allowed = [
        ("agent.schemas", name)
        for name, obj in vars(schemas).items()
        if isinstance(obj, type) and getattr(obj, "__module__", "") == "agent.schemas"
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    graph = StateGraph(ScoutState)

    graph.add_node("intake", intake_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("plan", plan_node)
    graph.add_node("approve_plan", approve_plan_node)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", route_after_intake, {"clarify": "clarify", "plan": "plan", "end": END}
    )
    graph.add_edge("clarify", "intake")
    graph.add_edge("plan", "approve_plan")
    # Fetching is added in the next stage; until then an approved plan ends the run.
    graph.add_conditional_edges("approve_plan", route_after_approval, {"fetch": END, "end": END})

    return graph.compile(checkpointer=checkpointer or InMemorySaver(serde=checkpoint_serializer()))
