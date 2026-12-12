import pytest

from agent.graph import build_graph
from agent.llm.pool import set_pool_factory
from agent.memory import compare, open_persistent
from agent.runner import Runner
from agent.tools import set_clients_factory
from tests.fakes import FakePool, install_fake_clients
from tests.test_graph_analyse import extract_all, faithful_writer
from tests.test_graph_intake import AMBIGUOUS, CLEAR, PLAN, RESOLVED

NO_COUNTRY = {
    "request": {"role": "Data Analyst", "location": "Hyderabad", "country": None},
    "is_clear": True,
}


@pytest.fixture
def pool():
    pool = FakePool(
        {
            "IntakeAssessment": [CLEAR],
            "SearchPlan": [PLAN],
            "BatchExtraction": [extract_all],
            "BriefNarrative": [faithful_writer],
        }
    )
    set_pool_factory(lambda: pool)
    install_fake_clients()
    yield pool
    set_pool_factory(None)
    set_clients_factory(None)


def test_second_brief_reports_changes_since_the_first(pool):
    runner = Runner()
    first = runner.start("Data Analyst, Bangalore", approve_plan=False).state["brief"]
    assert first.since_last == []
    install_fake_clients(per_call=50)
    second = runner.start("Data Analyst, Bangalore", approve_plan=False).state
    brief = second["brief"]
    assert brief.since_last[0] == "Relevant postings 80 to 100 (+25%)"
    assert brief.since_last_date == first.generated_at
    assert "## Since your last brief" in second["brief_markdown"]


def test_saved_country_resolves_the_next_request(pool):
    runner = Runner()
    runner.start("Data Analyst, Bangalore", approve_plan=False)
    seen = []

    def capture(messages):
        seen.append(messages[-1].content)
        return NO_COUNTRY

    pool.scripts["IntakeAssessment"] = [capture]
    state = runner.start("Data Analyst, Hyderabad", approve_plan=False).state
    assert "Saved preferences from this user's earlier runs: country in, currency INR" in seen[0]
    assert state["request"].country == "in" and state["request"].currency == "INR"
    assert any("your usual country from earlier runs" in a for a in state["assumptions"])


def test_memory_is_kept_per_user(pool):
    graph = build_graph()
    Runner(graph, user="asha").start("Data Analyst, Bangalore", approve_plan=False)
    other = Runner(graph, user="ben").start("Data Analyst, Bangalore", approve_plan=False)
    assert other.state["brief"].since_last == []


def test_offline_runs_do_not_become_history(pool, monkeypatch):
    monkeypatch.setenv("OFFLINE", "true")
    from agent.config import get_settings

    get_settings.cache_clear()
    runner = Runner()
    runner.start("Data Analyst, Bangalore", approve_plan=False)
    again = runner.start("Data Analyst, Bangalore", approve_plan=False)
    assert again.state["brief"].since_last == []


def test_sqlite_keeps_memory_and_paused_runs_across_restarts(pool, tmp_path):
    saver, store = open_persistent(tmp_path)
    Runner(build_graph(saver, store)).start("Data Analyst, Bangalore", approve_plan=False)

    pool.scripts["IntakeAssessment"] = [AMBIGUOUS, RESOLVED, CLEAR]
    paused = Runner(build_graph(saver, store)).start("Engineer, Texas", approve_plan=False)
    assert paused.status == "paused"

    # A new process: fresh connections to the same files.
    saver2, store2 = open_persistent(tmp_path)
    restarted = Runner(build_graph(saver2, store2))
    done = restarted.resume(paused.thread_id, ["software", "Austin"])
    assert done.status == "done"
    pool.scripts["IntakeAssessment"] = [CLEAR]
    again = restarted.start("Data Analyst, Bangalore", approve_plan=False)
    assert again.state["brief"].since_last  # remembered from the first process
    assert (tmp_path / "checkpoints.db").exists() and (tmp_path / "memory.db").exists()


def test_compare_skips_pay_in_different_currencies():
    prev = {
        "postings_relevant": 10,
        "median_pay": 900_000,
        "currency": "INR",
        "outlook": "Competitive",
        "top_skills": ["SQL"],
    }
    cur = {
        "postings_relevant": 12,
        "median_pay": 95_000,
        "currency": "USD",
        "outlook": "Hard to fill",
        "top_skills": ["SQL", "Python"],
    }
    lines = compare(prev, cur)
    assert lines == [
        "Relevant postings 10 to 12 (+20%)",
        "Hiring outlook moved from Competitive to Hard to fill",
        "New in the top skills: Python",
    ]
