from agent.schemas import Posting
from agent.state import merge_postings, merge_unique


def _p(pid, title="Data Analyst", company="Acme", location="Bangalore"):
    return Posting(id=pid, title=title, company=company, location=location)


def test_merge_drops_same_id():
    merged = merge_postings([_p("1")], [_p("1", title="Other")])
    assert [p.id for p in merged] == ["1"]


def test_merge_drops_same_job_on_another_board():
    merged = merge_postings([_p("1")], [_p("2", company="ACME")])
    assert [p.id for p in merged] == ["1"]


def test_merge_keeps_distinct_jobs_and_order():
    merged = merge_postings([_p("1")], [_p("2", company="Beta"), _p("3", location="Pune")])
    assert [p.id for p in merged] == ["1", "2", "3"]


def test_merge_handles_empty_sides():
    assert merge_postings(None, [_p("1")])[0].id == "1"
    assert merge_postings([_p("1")], None)[0].id == "1"


def test_merge_unique_keeps_order():
    assert merge_unique(["a", "b"], ["b", "c", "a"]) == ["a", "b", "c"]
