from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from agent.schemas import HiringRequest, IntakeAssessment, Posting, SearchPlan


def test_request_normalises_codes():
    req = HiringRequest(role="Data Analyst", location="Bangalore", country=" IN ", currency="inr")
    assert req.country == "in"
    assert req.currency == "INR"
    assert req.is_complete


def test_request_without_location_is_incomplete():
    assert not HiringRequest(role="Engineer").is_complete


def test_intake_allows_at_most_three_questions():
    with pytest.raises(ValidationError):
        IntakeAssessment(request=HiringRequest(), is_clear=False, questions=["a", "b", "c", "d"])


def test_search_plan_dedupes_titles_and_clamps():
    plan = SearchPlan(
        title_variants=["Data Analyst", "data analyst ", "BI Analyst"],
        location="Bangalore",
        country="IN",
    )
    assert plan.title_variants == ["Data Analyst", "BI Analyst"]
    assert plan.country == "in"
    assert (
        SearchPlan(
            title_variants=["x"], location="y", country="in", max_days_old=400, target_postings=5
        ).max_days_old
        == 90
    )
    with pytest.raises(ValidationError):
        SearchPlan(title_variants=[], location="y", country="in")


def test_posting_dates_become_utc():
    ist = timezone(timedelta(hours=5, minutes=30))
    naive = Posting(id="1", title="t", created=datetime(2026, 12, 10, 8, 0))
    aware = Posting(id="2", title="t", created=datetime(2026, 12, 10, 13, 30, tzinfo=ist))
    assert naive.created.tzinfo == timezone.utc
    assert aware.created == datetime(2026, 12, 10, 8, 0, tzinfo=timezone.utc)


def test_dedupe_key_ignores_case_and_punctuation():
    a = Posting(id="1", title="Data Analyst!", company="Acme Ltd.", location="Bangalore")
    b = Posting(id="2", title="data analyst", company="ACME LTD", location="bangalore")
    assert a.dedupe_key == b.dedupe_key


def test_estimated_salary_is_not_disclosed_pay():
    assert not Posting(id="1", title="t", salary_min=10, salary_is_estimate=True).has_disclosed_pay
    assert Posting(id="2", title="t", salary_max=10).has_disclosed_pay
    assert not Posting(id="3", title="t").has_disclosed_pay
