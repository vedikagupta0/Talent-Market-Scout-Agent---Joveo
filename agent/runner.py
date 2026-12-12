"""Drive the graph through its pauses. Shared by the CLI and the web UI.

A run is identified by a thread id. The checkpointer stores state per thread,
so a paused run resumes from the node that paused, with the answers added.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from agent.config import get_settings
from agent.graph import build_graph
from agent.memory import open_persistent

UpdateHook = Callable[[str, dict[str, Any]], None]
RECURSION_LIMIT = 60


class RunTimeout(TimeoutError):
    """The run went past its time limit. State up to the last finished node is saved."""


@dataclass
class Step:
    thread_id: str
    status: Literal["paused", "done", "failed"]
    pause: dict[str, Any] | None = None
    state: dict[str, Any] = field(default_factory=dict)

    @property
    def error(self) -> str | None:
        return self.state.get("fatal_error")


def default_graph() -> CompiledStateGraph:
    settings = get_settings()
    if settings.persist:
        checkpointer, store = open_persistent(settings.cache_dir)
        return build_graph(checkpointer, store)
    return build_graph()


class Runner:
    def __init__(self, graph: CompiledStateGraph | None = None, *, user: str = "default") -> None:
        self.graph = graph or default_graph()
        self.user = user

    def _config(self, thread_id: str, user: str | None = None) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id, "user_id": user or self.user},
            "recursion_limit": RECURSION_LIMIT,
            # Analysis batches run in parallel, but only a few at once to respect rate limits.
            "max_concurrency": get_settings().llm_parallel_batches,
        }

    def start(
        self,
        request: str,
        *,
        approve_plan: bool | None = None,
        thread_id: str | None = None,
        on_update: UpdateHook | None = None,
        timeout_seconds: float | None = None,
        user: str | None = None,
    ) -> Step:
        thread_id = thread_id or uuid.uuid4().hex[:12]
        payload: dict[str, Any] = {"raw_request": request}
        if approve_plan is not None:
            payload["approve_plan"] = approve_plan
        return self._drive(payload, thread_id, on_update, timeout_seconds, user)

    def resume(
        self,
        thread_id: str,
        value: Any,
        *,
        on_update: UpdateHook | None = None,
        timeout_seconds: float | None = None,
        user: str | None = None,
    ) -> Step:
        if not self.is_paused(thread_id):
            raise ValueError(f"run {thread_id} is not waiting for input")
        return self._drive(Command(resume=value), thread_id, on_update, timeout_seconds, user)

    def is_paused(self, thread_id: str) -> bool:
        snapshot = self.graph.get_state(self._config(thread_id))
        return bool(snapshot.interrupts)

    def _drive(
        self,
        payload: Any,
        thread_id: str,
        on_update: UpdateHook | None,
        timeout_seconds: float | None = None,
        user: str | None = None,
    ) -> Step:
        config = self._config(thread_id, user)
        deadline = time.monotonic() + timeout_seconds if timeout_seconds else None
        for chunk in self.graph.stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node != "__interrupt__" and on_update and isinstance(update, dict):
                    on_update(node, update)
            if deadline is not None and time.monotonic() > deadline:
                raise RunTimeout(f"run {thread_id} passed its {timeout_seconds:.0f}s limit")
        snapshot = self.graph.get_state(config)
        state = dict(snapshot.values)
        if snapshot.interrupts:
            return Step(thread_id, "paused", snapshot.interrupts[0].value, state)
        return Step(thread_id, "failed" if state.get("fatal_error") else "done", None, state)
