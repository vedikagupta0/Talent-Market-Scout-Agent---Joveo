import pytest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from agent.schemas import Posting
from agent.sources.base import SearchResult
from agent.sources.errors import BudgetExhausted
from agent.tools import Clients, search_company_boards, search_job_postings, set_clients_factory


class FakeJSearch:
    def __init__(self, error=None):
        self.calls = []
        self.error = error

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        postings = [Posting(id=f"j{i}", title="Data Analyst", salary_min=1.0) for i in range(3)]
        return SearchResult(source="jsearch", query="q", postings=postings, credits_used=1)


class FakeBoards:
    def search(self, **kwargs):
        return SearchResult(source="company_boards", query="q", notes=["scanned 0 openings"])


@pytest.fixture
def fake():
    jsearch = FakeJSearch()
    set_clients_factory(lambda: Clients(jsearch=jsearch, boards=FakeBoards()))
    yield jsearch
    set_clients_factory(None)


def _call(tool, args, thread="t1"):
    return tool.invoke(
        {"type": "tool_call", "name": tool.name, "args": args, "id": "call_1"},
        config={"configurable": {"thread_id": thread}},
    )


def test_search_job_postings_updates_state_and_summarises(fake):
    out = _call(
        search_job_postings,
        {"title": "Data Analyst", "location": "Bangalore", "country": "in", "max_postings": 25},
    )
    assert isinstance(out, Command)
    assert len(out.update["postings"]) == 3
    msg = out.update["messages"][0]
    assert isinstance(msg, ToolMessage) and msg.tool_call_id == "call_1"
    assert "postings returned: 3" in msg.content
    assert fake.calls[0]["pages"] == 3 and fake.calls[0]["run_id"] == "t1"


def test_source_errors_become_notes_not_crashes():
    set_clients_factory(
        lambda: Clients(
            jsearch=FakeJSearch(BudgetExhausted("jsearch", "used up")), boards=FakeBoards()
        )
    )
    try:
        out = _call(search_job_postings, {"title": "A", "location": "B", "country": "in"})
    finally:
        set_clients_factory(None)
    assert "postings" not in out.update
    assert "used up" in out.update["errors"][0]
    assert "error:" in out.update["messages"][0].content


def test_company_boards_tool(fake):
    out = _call(
        search_company_boards,
        {"titles": ["Data Analyst"], "location": "Bangalore", "country": "in"},
    )
    assert out.update["postings"] == []
    assert "scanned 0 openings" in out.update["messages"][0].content


def test_model_facing_schema_hides_injected_args():
    schema = search_job_postings.tool_call_schema.model_json_schema()
    assert "tool_call_id" not in schema["properties"]
    assert "config" not in schema["properties"]
