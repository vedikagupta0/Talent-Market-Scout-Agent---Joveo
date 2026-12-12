from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage

from agent.llm.errors import AllModelsFailed
from agent.llm.pool import set_pool_factory
from agent.nodes.fetch import likely_relevant, screen_node
from agent.runner import Runner
from agent.schemas import HiringRequest, Posting, SearchPlan
from agent.sources.errors import BudgetExhausted
from agent.tools import set_clients_factory
from tests.fakes import FakePool, install_fake_clients
from tests.test_graph_intake import CLEAR, PLAN


def _call(name, args, i):
    return {"name": name, "args": args, "id": f"call_{i}", "type": "tool_call"}


@pytest.fixture
def setup():
    pools = {}

    def make(per_call=40, error=None, tools=None, broaden=None):
        pool = FakePool({"IntakeAssessment": [CLEAR], "SearchPlan": [PLAN]})
        if tools is not None:
            pool.scripts["tools"] = list(tools)
        if broaden is not None:
            pool.scripts["SearchPlan"] = [PLAN, *broaden]
        set_pool_factory(lambda: pool)
        clients = install_fake_clients(per_call, error)
        pools["pool"] = pool
        return pool, clients

    yield make
    set_pool_factory(None)
    set_clients_factory(None)


def _run():
    return Runner().start("Data Analyst, Bangalore", approve_plan=False)


def test_model_chooses_tools_and_python_pins_the_plan(setup):
    turn1 = AIMessage(
        content="",
        tool_calls=[
            _call(
                "search_job_postings",
                {
                    "title": "Data Analyst",
                    "location": "Mumbai",
                    "country": "us",
                    "days": 60,
                    "max_postings": 500,
                },
                1,
            ),
            _call(
                "search_job_postings",
                {"title": "data analyst", "location": "x", "country": "in"},
                2,
            ),
            _call(
                "search_job_postings",
                {
                    "title": "Business Data Analyst",
                    "location": "x",
                    "country": "in",
                    "max_postings": 30,
                },
                3,
            ),
            _call(
                "search_company_boards",
                {"titles": ["Data Analyst"], "location": "x", "country": "in"},
                4,
            ),
        ],
    )
    done_msg = AIMessage(content="Searches complete.")
    pool, clients = setup(per_call=40, tools=[turn1, done_msg])
    step = _run()
    assert step.status == "done"
    calls = clients.jsearch.calls
    assert [c["title"] for c in calls] == ["Data Analyst", "Business Data Analyst"]
    assert all(
        c["location"] == "Bangalore" and c["country"] == "in" and c["days"] == 7 for c in calls
    )
    assert calls[0]["pages"] == 10  # 500 asked, capped at 100 postings
    assert clients.boards.calls and clients.boards.calls[0]["location"] == "Bangalore"
    assert step.state["fetch_attempts"] == 1
    assert len(step.state["candidate_ids"]) == 80
    assert ("fetch", "tools") in pool.calls


def test_too_few_postings_broadens_twice_then_continues(setup):
    pool, clients = setup(per_call=3)  # no tools scripted: direct search each pass
    pool.scripts["SearchPlan"] = [PLAN, AllModelsFailed("broaden", ["x"])]
    step = _run()
    assert step.status == "done"
    assert step.state["fetch_attempts"] == 3
    days = sorted({c["days"] for c in clients.jsearch.calls})
    assert days == [7, 14, 30]
    widened = [a for a in step.state["assumptions"] if "widened the search" in a]
    assert len(widened) == 2 and "window 7 to 14 days" in widened[0]
    assert "area Bangalore to in" in widened[1]
    notes = step.state["search_windows"]
    assert any(n.startswith("Pass 3:") for n in notes)


def test_broaden_uses_model_plan_but_keeps_country_and_titles(setup):
    wider = {
        **PLAN,
        "title_variants": ["MIS Analyst"],
        "location": "Karnataka",
        "country": "us",
        "max_days_old": 14,
    }
    pool, clients = setup(per_call=5, broaden=[wider, wider])
    step = _run()
    plan = step.state["search_plan"]
    assert plan.country == "in" and plan.location == "Karnataka"
    assert plan.title_variants[:3] == ["Data Analyst", "Business Data Analyst", "MIS Analyst"]
    assert plan.max_days_old == 30


def test_fetch_model_outage_searches_directly(setup):
    pool, clients = setup(per_call=40, tools=[AllModelsFailed("fetch", ["groq: rate_limit"])])
    step = _run()
    assert step.status == "done" and len(clients.jsearch.calls) == 2
    assert any("Fetch agent unavailable" in e for e in step.state["errors"])


def test_model_that_never_calls_tools_falls_back(setup):
    pool, clients = setup(per_call=40, tools=[AIMessage(content="I think I know already.")])
    step = _run()
    assert len(clients.jsearch.calls) == 2
    assert len(step.state["candidate_ids"]) == 80


def test_source_errors_never_crash_the_run(setup):
    pool, clients = setup(error=BudgetExhausted("jsearch", "credit budget used up for this run"))
    step = _run()
    assert step.status == "done"
    assert step.state.get("candidate_ids") == []
    assert any("used up" in e for e in step.state["errors"])


def test_agent_turns_are_capped(setup):
    loop = [
        AIMessage(content="", tool_calls=[_call("search_job_postings", {"title": f"T{i}"}, i)])
        for i in range(10)
    ]
    pool, clients = setup(per_call=40, tools=loop)
    _run()
    first_pass = [c for c in clients.jsearch.calls if c["days"] == 7]
    assert len(first_pass) == 3  # a 4th turn's tool calls are not executed


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Senior Data Analyst", True),
        ("Data Analyst II", True),
        ("Business Analyst (Data Analysis)", True),
        ("Lead Data Management Analyst", True),
        ("Data Engineer", False),
        ("Sales Executive", False),
        ("Analyst", False),
    ],
)
def test_title_screen(title, expected):
    assert likely_relevant(title, ["Data Analyst"]) is expected


def test_screen_drops_old_and_off_title_and_caps(monkeypatch):
    monkeypatch.setenv("MAX_POSTINGS", "10")
    from agent.config import get_settings

    get_settings.cache_clear()
    now = datetime.now(timezone.utc)
    postings = [
        Posting(id=f"n{i}", title="Data Analyst", created=now - timedelta(hours=i))
        for i in range(15)
    ]
    postings += [
        Posting(id="old", title="Data Analyst", created=now - timedelta(days=20)),
        Posting(id="off", title="Chef", created=now),
        Posting(id="undated", title="Data Analyst"),
    ]
    state = {
        "postings": postings,
        "search_plan": SearchPlan.model_validate(PLAN),
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        "fetch_attempts": 1,
    }
    try:
        out = screen_node(state)
    finally:
        get_settings.cache_clear()
    assert out["candidate_ids"][:3] == ["n0", "n1", "n2"] and len(out["candidate_ids"]) == 10
    assert "1 off title, 1 outside the window, 6 beyond the 10 cap" in out["search_windows"][0]
