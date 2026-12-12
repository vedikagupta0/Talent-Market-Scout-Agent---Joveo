"""The agent as an explicit LangGraph StateGraph.

    START -> intake --(clear?)--> plan -> approve_plan -> start_fetch -> fetch_agent
                 |                              |                          |    ^
                 no -> clarify (pause)          cancelled -> END         tools  |
                        -> intake                                          |    |
                                                                           +----+
    fetch_agent -> screen --(enough postings?)--> analyse_batch x N (Send) -> aggregate
                     |                                                         |
                     too few, retries left -> broaden -> start_fetch    write_brief -> render
                                                                                   -> remember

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
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from agent import schemas
from agent.nodes.analyse import after_screen, aggregate_node, analyse_batch_node
from agent.nodes.brief import remember_node, render_node, write_brief_node
from agent.nodes.fetch import (
    broaden_node,
    fetch_agent_node,
    route_after_agent,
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


# Nodes that use memory declare a keyword only `store: BaseStore` parameter. LangGraph
# injects the compiled graph's store there. With postponed annotations an optional
# `store: BaseStore | None = None` is not recognised, so the parameter is required.


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None
) -> CompiledStateGraph:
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
    graph.add_node("analyse_batch", analyse_batch_node)
    graph.add_node("aggregate", aggregate_node)
    graph.add_node("write_brief", write_brief_node)
    graph.add_node("render", render_node)
    graph.add_node("remember", remember_node)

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
    # Second decision: broaden, or fan out one Send per analysis batch.
    graph.add_conditional_edges("screen", after_screen, ["broaden", "analyse_batch", "aggregate"])
    graph.add_edge("broaden", "start_fetch")
    graph.add_edge("analyse_batch", "aggregate")
    graph.add_edge("aggregate", "write_brief")
    graph.add_edge("write_brief", "render")
    graph.add_edge("render", "remember")
    graph.add_edge("remember", END)

    return graph.compile(
        checkpointer=checkpointer or InMemorySaver(serde=checkpoint_serializer()),
        store=store if store is not None else InMemoryStore(),
    )
