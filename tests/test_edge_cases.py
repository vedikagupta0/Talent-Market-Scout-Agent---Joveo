"""The five edge cases the assessment lists, each run through the whole graph."""

from datetime import datetime, timezone

import pytest

from agent.config import get_settings
from agent.llm.pool import set_pool_factory
from agent.runner import Runner
from agent.schemas import Posting
from agent.sources.base import SearchResult
from agent.sources.errors import SourceRateLimited, SourceUnavailable
from agent.tools import Clients, set_clients_factory
from tests.fakes import FakeBoards, FakeJSearch, FakePool, install_fake_clients
from tests.test_graph_analyse import extract_all, faithful_writer
from tests.test_graph_intake import AMBIGUOUS, CLEAR, PLAN, RESOLVED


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
    yield pool
    set_pool_factory(None)
    set_clients_factory(None)
    get_settings.cache_clear()


def _run(request="Data Analyst, Bangalore"):
    return Runner().start(request, approve_plan=False)


def test_large_volume_over_200_postings_is_capped_and_batched(pool):
    install_fake_clients(per_call=200)
    step = _run()
    stats = step.state["stats"]
    assert stats.postings_fetched == 250  # 400 unique fetched, newest 250 kept
    assert stats.postings_analysed == 250
    batches = step.state["batch_results"]
    assert len(batches) >= 5 and max(len(b.posting_ids) for b in batches) <= 50
    assert any("beyond the 250 cap" in w for w in step.state["search_windows"])


def test_niche_role_with_few_postings_continues_and_says_so(pool):
    install_fake_clients(per_call=2)
    step = _run()
    brief = step.state["brief"]
    assert step.status == "done" and brief.run_notes.fetch_attempts == 3
    assert brief.outlook.label.value == "Competitive" and "too few to judge" in brief.outlook.reason
    assert all(i.confidence.value == "Low" for i in brief.insights)
    assert any("findings are directional" in a for a in brief.run_notes.assumptions)


def test_vague_request_and_vague_answers(pool):
    pool.scripts["IntakeAssessment"] = [AMBIGUOUS, RESOLVED]
    install_fake_clients()
    runner = Runner()
    step = runner.start("Engineer, Texas", approve_plan=False)
    assert step.status == "paused" and len(step.pause["questions"]) == 2
    done = runner.resume(step.thread_id, ["whatever", ""])
    qa = done.state["brief"].run_notes.questions_and_answers
    assert [q.answer for q in qa] == ["whatever", "(no answer)"]
    assert done.status == "done"


class PayJSearch(FakeJSearch):
    """Postings with hourly, monthly, annual, text only, estimated and missing pay."""

    def search(self, **kwargs):
        self.calls.append(kwargs)
        now = datetime.now(timezone.utc)
        pays = [
            dict(salary_min=900_000, salary_max=1_100_000, salary_period_raw="YEAR"),
            dict(salary_min=60_000, salary_max=80_000, salary_period_raw="MONTH"),
            dict(salary_min=40, salary_max=50, currency="USD"),  # hourly, other currency
            dict(description="SQL and Excel. Salary: ₹8 - 12 LPA."),
            dict(salary_min=1_500_000, salary_is_estimate=True),
            dict(salary_min=250_000),  # monthly or annual? ambiguous
            dict(),
        ]
        postings = []
        for i in range(70):
            extra = {"description": "SQL and Excel", "currency": "INR", **pays[i % len(pays)]}
            postings.append(
                Posting(
                    id=f"{kwargs['title']}-{kwargs['days']}-{i}",
                    title=kwargs["title"],
                    company=f"Co {i}",
                    created=now,
                    **extra,
                )
            )
        return SearchResult(source="jsearch", query="q", postings=postings)


def test_missing_and_inconsistent_salary_data(pool):
    clients = Clients(jsearch=PayJSearch(), boards=FakeBoards())
    set_clients_factory(lambda: clients)
    step = _run()
    salary = step.state["stats"].salary
    assert salary.currency == "INR"
    assert salary.postings_total == 140
    assert salary.postings_with_pay == 60  # annual, monthly and text pay only
    assert salary.converted_count == 20  # the monthly ones
    assert salary.estimates_excluded == 20 and salary.ambiguous_count == 20
    assert salary.other_currency_excluded == 20  # USD values in an INR market
    pay = next(i for i in step.state["brief"].insights if i.dimension.value == "compensation")
    assert "60 of 140 postings that disclose pay" in pay.text


@pytest.mark.parametrize(
    "error",
    [
        SourceRateLimited("jsearch", "rate limited (HTTP 429)", retry_after=30),
        SourceUnavailable("jsearch", "request timed out"),
    ],
)
def test_jobs_api_rate_limits_timeouts_and_errors(pool, error):
    install_fake_clients(error=error)
    step = _run()
    assert step.status == "done"
    brief = step.state["brief"]
    assert brief.run_notes.fetch_attempts == 3
    assert any(error.message in e for e in brief.run_notes.errors)
    assert brief.insights[0].text.startswith("0 relevant postings")
