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


class FakeJSearch:
    """Returns `per_call` postings for each title, with ids unique per title."""

    def __init__(self, per_call: int = 40, error: Exception | None = None) -> None:
        self.per_call = per_call
        self.error = error
        self.calls: list[dict] = []

    def search(self, **kwargs):
        from datetime import datetime, timezone

        from agent.schemas import Posting
        from agent.sources.base import SearchResult

        self.calls.append(kwargs)
        if self.error:
            raise self.error
        title = kwargs["title"]
        now = datetime.now(timezone.utc)
        postings = [
            Posting(
                id=f"{title}-{kwargs.get('days')}-{i}",
                title=title,
                company=f"Co {i}",
                location=kwargs["location"],
                created=now,
                description="SQL and Excel",
            )
            for i in range(self.per_call)
        ]
        return SearchResult(
            source="jsearch", query=title, postings=postings, credits_used=len(postings) // 10
        )


class FakeBoards:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search(self, **kwargs):
        from agent.sources.base import SearchResult

        self.calls.append(kwargs)
        return SearchResult(source="company_boards", query="q", notes=["scanned 0 openings"])


def install_fake_clients(per_call: int = 40, error: Exception | None = None):
    from agent.tools import Clients, set_clients_factory

    clients = Clients(jsearch=FakeJSearch(per_call, error), boards=FakeBoards())
    set_clients_factory(lambda: clients)
    return clients
