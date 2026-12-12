import json
import re

import pytest

from agent.llm.errors import AllModelsFailed, ContextTooLarge
from agent.llm.pool import set_pool_factory
from agent.nodes.analyse import make_batches
from agent.runner import Runner
from agent.schemas import Confidence, Outlook, Posting
from agent.tools import set_clients_factory
from tests.fakes import FakePool, install_fake_clients
from tests.test_graph_intake import CLEAR, PLAN


def ids_in(messages):
    return re.findall(r'<posting id="([^"]+)">', messages[-1].content)


def extract_all(messages, relevant=True):
    return {
        "items": [
            {
                "posting_id": i,
                "relevant": relevant,
                "skills": ["SQL", "MS Excel"],
                "soft_skills": [],
                "seniority": "mid",
                "work_mode": "onsite",
            }
            for i in ids_in(messages)
        ]
    }


def faithful_writer(messages):
    data = json.loads(messages[1].content)
    findings = data["findings"]
    return {
        "summary": findings[0]["fact"] + ".",
        "insights": [{"id": f["id"], "text": f["fact"] + "."} for f in findings],
        "job_title": data["role"],
        "outlook_reason": data["hiring_outlook"]["basis"] + ".",
    }


def inventive_writer(messages):
    out = faithful_writer(messages)
    out["summary"] = "There are 9999 openings and pay rose 37%."
    return out


@pytest.fixture
def run():
    def go(*, per_call=40, extract=extract_all, writer=faithful_writer, monkeypatch=None):
        pool = FakePool(
            {
                "IntakeAssessment": [CLEAR],
                "SearchPlan": [PLAN],
                "BatchExtraction": [extract],
                "BriefNarrative": writer if isinstance(writer, list) else [writer],
            }
        )
        set_pool_factory(lambda: pool)
        install_fake_clients(per_call)
        step = Runner().start("Data Analyst, Bangalore", approve_plan=False)
        return step, pool

    yield go
    set_pool_factory(None)
    set_clients_factory(None)


def test_batches_respect_token_budget_and_size():
    postings = [
        Posting(id=f"p{i}", title="Data Analyst", description="x" * 1000) for i in range(30)
    ]
    batches = make_batches(postings, token_budget=3000, max_size=50)
    assert sum(len(b) for b in batches) == 30 and len(batches) > 2
    assert all(len(b) <= 8 for b in batches)
    assert [len(b) for b in make_batches(postings, token_budget=10**6, max_size=7)] == [7] * 4 + [2]
    huge = [Posting(id="h", title="t", description="y" * 50_000)]
    assert len(make_batches(huge, token_budget=1000, max_size=50)) == 1


def test_full_run_produces_a_traceable_brief(run):
    step, pool = run()
    assert step.status == "done"
    state = step.state
    brief = state["brief"]
    stats = state["stats"]
    assert stats.postings_relevant == 80
    extract_calls = [c for c in pool.calls if c[0] == "extract"]
    assert len(extract_calls) == len(state["batch_results"]) > 1  # fanned out with Send
    assert brief.role == "Data Analyst" and brief.location == "Bangalore"
    assert len(brief.insights) == len(state["insight_drafts"])
    demand = brief.insights[0]
    assert demand.text.startswith("80 relevant postings") and demand.confidence is Confidence.HIGH
    assert len(demand.posting_ids) == 80
    assert brief.recommendations.top_skills[:2] == ["Excel", "SQL"]
    assert brief.outlook.label is Outlook.COMPETITIVE
    assert len(brief.evidence) == 80
    assert brief.run_notes.fetch_attempts == 1 and brief.run_notes.postings_analysed == 80
    md = state["brief_markdown"]
    for section in (
        "# Talent market brief: Data Analyst, Bangalore",
        "## Summary",
        "## Hiring outlook",
        "## Insights",
        "## Recommendations",
        "## Market snapshot",
        "## Run notes",
        "## Evidence",
    ):
        assert section in md
    assert json.loads(brief.model_dump_json())["outlook"]["label"] == "Competitive"


def test_irrelevant_postings_are_not_counted(run):
    step, _ = run(extract=lambda m: extract_all(m, relevant=False))
    assert step.state["stats"].postings_relevant == 0
    assert step.state["brief"].insights[0].text.startswith("0 relevant postings")


def test_writer_that_invents_numbers_is_corrected_then_replaced(run):
    step, pool = run(writer=[inventive_writer, inventive_writer])
    brief = step.state["brief"]
    assert "9999" not in brief.summary and brief.summary.startswith("80 relevant postings")
    assert any("Number check failed twice" in a for a in brief.run_notes.assumptions)
    assert len([c for c in pool.calls if c[0] == "write"]) == 2


def test_writer_gets_a_second_chance(run):
    step, _ = run(writer=[inventive_writer, faithful_writer])
    notes = step.state["brief"].run_notes.assumptions
    assert not any("Number check" in a for a in notes)


def test_writer_outage_uses_template(run):
    step, _ = run(writer=[AllModelsFailed("write", ["x"])])
    brief = step.state["brief"]
    assert brief.summary.startswith("80 relevant postings")
    assert any("Writer model unavailable" in a for a in brief.run_notes.assumptions)


def test_oversized_batch_is_split_in_half(run):
    def picky(messages):
        if len(ids_in(messages)) > 3:
            raise ContextTooLarge("too big")
        return extract_all(messages)

    step, _ = run(extract=picky)
    assert step.state["stats"].postings_analysed == 80


def test_failed_batch_is_reported_and_others_still_count(run):
    seen = {"n": 0}

    def flaky(messages):
        seen["n"] += 1
        if seen["n"] == 1:
            raise AllModelsFailed("extract", ["groq: rate_limit"])
        return extract_all(messages)

    step, _ = run(extract=flaky)
    stats = step.state["stats"]
    assert 0 < stats.postings_analysed < 80
    assert any("could not be analysed" in e for e in step.state["errors"])
    assert any("could not be analysed" in a for a in step.state["brief"].run_notes.assumptions)


def test_model_output_for_unknown_or_repeated_ids_is_ignored(run):
    def noisy(messages):
        out = extract_all(messages)
        out["items"] += [dict(out["items"][0]), {**out["items"][0], "posting_id": "made-up"}]
        return out

    step, _ = run(extract=noisy)
    assert step.state["stats"].postings_analysed == 80


def test_no_postings_still_produces_a_brief(run):
    step, _ = run(per_call=0)
    assert step.status == "done"
    brief = step.state["brief"]
    assert brief.run_notes.fetch_attempts == 3
    assert brief.insights[0].text.startswith("0 relevant postings")
    assert brief.recommendations.salary_band is None
    assert "Only 0 relevant postings were found after 3 search passes" in " ".join(
        brief.run_notes.assumptions
    )


def test_offline_briefs_are_labelled_synthetic(run, monkeypatch):
    monkeypatch.setenv("OFFLINE", "true")
    from agent.config import get_settings

    get_settings.cache_clear()
    step, _ = run()
    assert step.state["brief"].run_notes.data_source == "offline (synthetic test data)"
    assert "OFFLINE DEMO" in step.state["brief_markdown"]
