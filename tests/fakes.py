"""Test doubles for the LLM pool."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from agent.llm.errors import AllModelsFailed


class FakePool:
    """Returns scripted answers per schema name. A callable gets the messages."""

    def __init__(self, scripts: dict[str, list[Any]] | None = None) -> None:
        self.scripts = defaultdict(list, {k: list(v) for k, v in (scripts or {}).items()})
        self.calls: list[tuple[str, str]] = []

    def structured(self, schema, messages, *, task, use_cache=True):
        self.calls.append((task, schema.__name__))
        queue = self.scripts[schema.__name__]
        if not queue:
            raise AllModelsFailed(task, ["fake: nothing scripted"])
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(messages)
        return schema.model_validate(item if isinstance(item, dict) else item.model_dump()), "fake"

    def with_tools(self, tools, messages, *, task):
        self.calls.append((task, "tools"))
        queue = self.scripts["tools"]
        if not queue:
            raise AllModelsFailed(task, ["fake: nothing scripted"])
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item, "fake"
