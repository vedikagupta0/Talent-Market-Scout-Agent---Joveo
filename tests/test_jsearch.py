from datetime import timezone

import httpx
import pytest

from agent.sources.budget import CreditBudget
from agent.sources.cache import DiskCache
from agent.sources.errors import BudgetExhausted, SourceAuthError
from agent.sources.jsearch import JSearchClient, build_query, date_posted_for, normalise_job
from tests.conftest import mock_client


@pytest.mark.parametrize(
    ("days", "expected"), [(1, "today"), (3, "3days"), (7, "week"), (14, "month"), (90, "all")]
)
def test_date_window_maps_to_widest_covering_filter(days, expected):
    assert date_posted_for(days) == expected


def test_normalise_job_maps_fields(jsearch_payload):
    item = next(i for i in jsearch_payload["data"] if i["job_salary_period"] == "MONTH")
    posting = normalise_job(item, country="in", query="q")
    assert posting.id.startswith("jsearch:")
    assert posting.location == "Bengaluru, Karnataka, IN"
    assert posting.created.tzinfo == timezone.utc
    assert posting.salary_period_raw == "MONTH"
    assert posting.currency == "INR"
    assert posting.has_disclosed_pay


def test_normalise_job_rejects_items_without_id():
    assert normalise_job({"job_title": "x"}, country="in", query="q") is None


def _client(tmp_path, handler, *, key="k", per_run=20):
    budget = CreditBudget(
        tmp_path / "u.json", source="jsearch", monthly_limit=200, per_run_limit=per_run
    )
    return JSearchClient(
        api_key=key,
        budget=budget,
        cache=DiskCache(tmp_path / "cache"),
        http=mock_client(handler),
    ), budget


def test_live_search_charges_requested_pages_and_caches(tmp_path, jsearch_payload):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=jsearch_payload)

    client, budget = _client(tmp_path, handler)
    args = dict(
        title="Data Analyst", location="Bangalore", country="IN", days=7, pages=6, run_id="r1"
    )
    first = client.search(**args)
    assert first.credits_used == 6 and len(first.postings) == 60
    params = dict(seen[0].url.params)
    assert params["query"] == build_query("Data Analyst", "Bangalore")
    assert params["country"] == "in" and params["date_posted"] == "week"
    assert seen[0].headers["x-api-key"] == "k"

    second = client.search(**args)
    assert second.from_cache and second.credits_used == 0
    assert len(seen) == 1 and budget.used_by_run("r1") == 6


def test_budget_trims_pages_then_blocks(tmp_path, jsearch_payload):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=jsearch_payload)

    client, _ = _client(tmp_path, handler, per_run=3)
    result = client.search(title="A", location="B", country="in", days=7, pages=5, run_id="r")
    assert result.credits_used == 3
    assert seen[0].url.params["num_pages"] == "3"
    assert any("budget allowed 3 of 5" in n for n in result.notes)
    with pytest.raises(BudgetExhausted):
        client.search(title="C", location="B", country="in", days=7, pages=1, run_id="r")


def test_missing_key_fails_before_any_call(tmp_path):
    client, budget = _client(tmp_path, lambda r: httpx.Response(200, json={}), key=None)
    with pytest.raises(SourceAuthError):
        client.search(title="A", location="B", country="in", days=7, pages=1, run_id="r")
    assert budget.used_this_month() == 0


def test_offline_reads_matching_fixture(tmp_path, fixtures_dir):
    client = JSearchClient(
        api_key=None,
        budget=CreditBudget(tmp_path / "u.json", source="j", monthly_limit=1, per_run_limit=1),
        offline=True,
        fixtures_dir=fixtures_dir / "jsearch",
    )
    result = client.search(
        title="Data Analyst", location="Bangalore", country="in", days=7, pages=6, run_id="r"
    )
    assert len(result.postings) == 60 and result.credits_used == 0
    fallback = client.search(
        title="Plumber", location="Agra", country="in", days=7, pages=1, run_id="r"
    )
    assert "default_in.json" in fallback.notes[-1]
