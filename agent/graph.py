"""The agent as an explicit LangGraph StateGraph.

    START -> intake --(clear?)--> plan -> approve_plan -> start_fetch -> fetch_agent
                 |                              |                          |    ^
                 no -> clarify (pause)          cancelled -> END         tools  |
                        -> intake                                          |    |
                                                                           +----+
    fetch_agent -> screen --(enough postings?)--> analyse ...
                     |
                     too few, retries left -> broaden -> start_fetch

Routing decisions live in small functions next to their nodes, so each edge
can be read and tested on its own.
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from agent import schemas
from agent.nodes.fetch import (
    broaden_node,
    fetch_agent_node,
    route_after_agent,
    route_after_screen,
    screen_node,
    start_fetch_node,
)
from agent.nodes.intake import clarify_node, intake_node, route_after_intake
from agent.nodes.plan import approve_plan_node, plan_node, route_after_approval
from agent.state import ScoutState
from agent.tools import JOB_TOOLS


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
    graph.add_node("start_fetch", start_fetch_node)
    graph.add_node("fetch_agent", fetch_agent_node)
    graph.add_node("tools", ToolNode(JOB_TOOLS))
    graph.add_node("screen", screen_node)
    graph.add_node("broaden", broaden_node)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", route_after_intake, {"clarify": "clarify", "plan": "plan", "end": END}
    )
    graph.add_edge("clarify", "intake")
    graph.add_edge("plan", "approve_plan")
    graph.add_conditional_edges(
        "approve_plan", route_after_approval, {"fetch": "start_fetch", "end": END}
    )

    graph.add_edge("start_fetch", "fetch_agent")
    graph.add_conditional_edges(
        "fetch_agent", route_after_agent, {"tools": "tools", "screen": "screen"}
    )
    graph.add_edge("tools", "fetch_agent")
    # Analysis is added in the next stage; until then enough postings ends the run.
    graph.add_conditional_edges(
        "screen", route_after_screen, {"analyse": END, "broaden": "broaden"}
    )
    graph.add_edge("broaden", "start_fetch")

    return graph.compile(checkpointer=checkpointer or InMemorySaver(serde=checkpoint_serializer()))
