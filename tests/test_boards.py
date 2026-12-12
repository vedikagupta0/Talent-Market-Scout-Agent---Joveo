from datetime import datetime, timezone

import httpx

from agent.schemas import Posting
from agent.sources.boards import (
    Board,
    CompanyBoardsClient,
    load_boards,
    location_matches,
    normalise_board_payload,
    title_matches,
)
from tests.conftest import mock_client

NOW = datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc)


def test_title_matching_needs_every_word_of_a_variant():
    assert title_matches("Senior Data Analyst", ["Data Analyst"])
    assert not title_matches("Data Engineer", ["Data Analyst"])
    assert title_matches("BI Analyst", ["Data Analyst", "BI Analyst"])


def test_location_matching_handles_city_aliases_and_remote():
    def p(loc):
        return Posting(id="1", title="t", location=loc)

    assert location_matches(p("Bengaluru, India"), "Bangalore", "in")
    assert location_matches(p("Remote - India"), "Bangalore", "in")
    assert not location_matches(p("Remote - US"), "Bangalore", "in")
    assert not location_matches(p("Lincroft, NJ"), "Delhi NCR", "in")
    assert location_matches(p("Pune, India"), "India", "in")


def test_each_ats_normalises(fixtures_dir):
    for ats, slug in (
        ("greenhouse", "synthetic-gh"),
        ("lever", "synthetic-lv"),
        ("ashby", "synthetic-ab"),
    ):
        board = Board(name=slug, ats=ats, slug=slug, countries=("in",))
        path = fixtures_dir / "boards" / f"{ats}_{slug}.json"
        import json

        postings = normalise_board_payload(json.loads(path.read_text()), board)
        assert postings and all(p.source == "company_boards" for p in postings)
        assert all(p.created is not None for p in postings)
    lever = normalise_board_payload(
        json.loads((fixtures_dir / "boards" / "lever_synthetic-lv.json").read_text()),
        Board(name="L", ats="lever", slug="synthetic-lv"),
    )[0]
    assert lever.salary_period_raw == "YEAR" and lever.currency == "INR"


def test_offline_search_filters_title_location_and_date(fixtures_dir):
    client = CompanyBoardsClient(
        boards=load_boards(fixtures_dir / "company_boards.yaml"),
        offline=True,
        fixtures_dir=fixtures_dir / "boards",
    )
    result = client.search(
        titles=["Data Analyst"], location="Bangalore", country="in", days=30, now=NOW
    )
    titles = sorted(p.title for p in result.postings)
    assert titles == ["Data Analyst", "Data Analyst, Growth", "Senior Data Analyst"]
    # Offline dates shift together so the newest is now; the Lever posting is 2 days older.
    recent = client.search(
        titles=["Data Analyst"], location="Bangalore", country="in", days=1, now=NOW
    )
    assert "Senior Data Analyst" not in {p.title for p in recent.postings}


def test_bad_slug_is_reported_not_raised():
    def handler(request):
        return httpx.Response(404)

    client = CompanyBoardsClient(
        boards=[Board(name="Nope", ats="greenhouse", slug="nope", countries=("in",))],
        http=mock_client(handler),
    )
    result = client.search(titles=["x"], location="Pune", country="in", days=7, now=NOW)
    assert result.postings == []
    assert any("board not found" in n for n in result.notes)


def test_boards_for_other_countries_are_skipped():
    client = CompanyBoardsClient(boards=[Board(name="A", ats="lever", slug="a", countries=("us",))])
    result = client.search(titles=["x"], location="Pune", country="in", days=7, now=NOW)
    assert "no company boards configured" in result.notes[0]


def test_real_boards_file_parses(fixtures_dir):
    boards = load_boards(fixtures_dir.parent / "data" / "company_boards.yaml")
    assert len(boards) >= 20
    assert {b.ats for b in boards} == {"greenhouse", "lever", "ashby"}
