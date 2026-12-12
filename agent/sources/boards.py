"""Public company job boards: Greenhouse, Lever and Ashby.

These are the official, documented, unauthenticated APIs companies use to
publish their own openings. No key, no credits. Coverage is limited to the
companies listed in the boards file, so this source complements JSearch.
"""

from __future__ import annotations

import html
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from agent.schemas import Posting
from agent.sources.base import SearchResult, rebase_dates
from agent.sources.cache import DiskCache
from agent.sources.errors import SourceError, SourceNotFound
from agent.sources.geo import currency_for, is_country_level, location_names
from agent.sources.http import build_client, get_json

log = logging.getLogger(__name__)

SOURCE = "company_boards"
SUPPORTED_ATS = ("greenhouse", "lever", "ashby")

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
_WORD = re.compile(r"[a-z0-9+#.]+")


@dataclass(frozen=True)
class Board:
    name: str
    ats: str
    slug: str
    countries: tuple[str, ...] = field(default_factory=tuple)


def load_boards(path: Path) -> list[Board]:
    path = Path(path)
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    boards = []
    for entry in raw.get("boards", []):
        ats = str(entry.get("ats", "")).lower()
        if ats not in SUPPORTED_ATS or not entry.get("slug"):
            log.warning("skipping board entry %r", entry)
            continue
        boards.append(
            Board(
                name=entry.get("name") or entry["slug"],
                ats=ats,
                slug=str(entry["slug"]),
                countries=tuple(c.lower() for c in entry.get("countries", [])),
            )
        )
    return boards


def board_url(board: Board) -> str:
    if board.ats == "greenhouse":
        return f"https://boards-api.greenhouse.io/v1/boards/{board.slug}/jobs"
    if board.ats == "lever":
        return f"https://api.lever.co/v0/postings/{board.slug}"
    return f"https://api.ashbyhq.com/posting-api/job-board/{board.slug}"


def board_params(board: Board) -> dict[str, str]:
    if board.ats == "greenhouse":
        return {"content": "true", "pay_transparency": "true"}
    if board.ats == "lever":
        return {"mode": "json"}
    return {"includeCompensation": "true"}


def html_to_text(raw: str | None) -> str:
    if not raw:
        return ""
    text = html.unescape(html.unescape(raw))
    text = _TAG.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def _iso(value: Any) -> datetime | None:
    if isinstance(value, (int, float)) and value > 0:
        seconds = value / 1000 if value > 10**11 else value
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def normalise_greenhouse(item: dict[str, Any], board: Board) -> Posting | None:
    if not item.get("id") or not item.get("title"):
        return None
    pay = (item.get("pay_input_ranges") or [None])[0] or {}
    low = pay.get("min_cents")
    high = pay.get("max_cents")
    return Posting(
        id=f"greenhouse:{board.slug}:{item['id']}",
        title=item["title"].strip(),
        company=board.name,
        location=(item.get("location") or {}).get("name"),
        description=html_to_text(item.get("content")),
        created=_iso(item.get("first_published") or item.get("updated_at")),
        url=item.get("absolute_url"),
        salary_min=low / 100 if isinstance(low, (int, float)) and low > 0 else None,
        salary_max=high / 100 if isinstance(high, (int, float)) and high > 0 else None,
        salary_period_raw="YEAR" if pay else None,
        currency=pay.get("currency_type"),
        source=SOURCE,
        publisher=f"{board.name} careers (Greenhouse)",
    )


_LEVER_INTERVAL = {
    "per-year-salary": "YEAR",
    "per-month-salary": "MONTH",
    "per-week-salary": "WEEK",
    "per-day-wage": "DAY",
    "per-hour-wage": "HOUR",
}


def normalise_lever(item: dict[str, Any], board: Board) -> Posting | None:
    if not item.get("id") or not item.get("text"):
        return None
    categories = item.get("categories") or {}
    salary = item.get("salaryRange") or {}
    parts = [item.get("descriptionPlain") or html_to_text(item.get("description"))]
    for block in item.get("lists") or []:
        parts.append(f"{block.get('text', '')}: {html_to_text(block.get('content'))}")
    return Posting(
        id=f"lever:{board.slug}:{item['id']}",
        title=item["text"].strip(),
        company=board.name,
        location=categories.get("location"),
        description=" ".join(p for p in parts if p).strip(),
        created=_iso(item.get("createdAt")),
        url=item.get("hostedUrl"),
        salary_min=salary.get("min") or None,
        salary_max=salary.get("max") or None,
        salary_period_raw=_LEVER_INTERVAL.get(str(salary.get("interval", "")).lower()),
        currency=salary.get("currency"),
        employment_type=categories.get("commitment"),
        is_remote=(item.get("workplaceType") == "remote") or None,
        source=SOURCE,
        publisher=f"{board.name} careers (Lever)",
    )


_ASHBY_INTERVAL = {
    "1 YEAR": "YEAR",
    "1 MONTH": "MONTH",
    "1 WEEK": "WEEK",
    "1 DAY": "DAY",
    "1 HOUR": "HOUR",
}


def normalise_ashby(item: dict[str, Any], board: Board) -> Posting | None:
    if not item.get("id") or not item.get("title"):
        return None
    locations = [item.get("location")] + [
        loc.get("location") for loc in item.get("secondaryLocations") or []
    ]
    low = high = currency = period = None
    for comp in (item.get("compensation") or {}).get("summaryComponents") or []:
        if comp.get("compensationType") == "Salary":
            low, high = comp.get("minValue"), comp.get("maxValue")
            currency = comp.get("currencyCode")
            period = _ASHBY_INTERVAL.get(str(comp.get("interval", "")).upper())
            break
    return Posting(
        id=f"ashby:{board.slug}:{item['id']}",
        title=item["title"].strip(),
        company=board.name,
        location="; ".join(loc for loc in locations if loc) or None,
        description=item.get("descriptionPlain") or html_to_text(item.get("descriptionHtml")),
        created=_iso(item.get("publishedAt")),
        url=item.get("jobUrl"),
        salary_min=low or None,
        salary_max=high or None,
        salary_period_raw=period,
        currency=currency,
        employment_type=item.get("employmentType"),
        is_remote=item.get("isRemote"),
        source=SOURCE,
        publisher=f"{board.name} careers (Ashby)",
    )


def normalise_board_payload(payload: Any, board: Board) -> list[Posting]:
    if board.ats == "greenhouse":
        items, fn = (payload or {}).get("jobs", []), normalise_greenhouse
    elif board.ats == "lever":
        items, fn = payload if isinstance(payload, list) else [], normalise_lever
    else:
        items, fn = (payload or {}).get("jobs", []), normalise_ashby
    postings = []
    for item in items:
        try:
            posting = fn(item, board)
        except (TypeError, ValueError, AttributeError) as exc:
            log.debug("skip malformed %s item: %s", board.ats, exc)
            continue
        if posting is not None:
            postings.append(posting)
    return postings


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def title_matches(title: str, variants: list[str]) -> bool:
    """True when every word of any requested title variant appears in the title."""
    words = _words(title)
    return any(_words(v) and _words(v) <= words for v in variants)


def location_matches(posting: Posting, location: str, country: str) -> bool:
    text = (posting.location or "").lower()
    if not text:
        return False
    if any(_has_word(text, name) for name in location_names(location, country)):
        return True
    # A remote role open in the requested country counts for a city search too.
    country_names = [n for n in location_names(country, country) if len(n) > 2]
    remote_here = _has_word(text, "remote") and any(_has_word(text, n) for n in country_names)
    return remote_here and not is_country_level(location, country)


def _has_word(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text) is not None


class CompanyBoardsClient:
    def __init__(
        self,
        *,
        boards: list[Board],
        cache: DiskCache | None = None,
        http: httpx.Client | None = None,
        offline: bool = False,
        fixtures_dir: Path = Path("fixtures/boards"),
        max_workers: int = 8,
    ) -> None:
        self.boards = boards
        self.cache = cache
        self.http = http or build_client()
        self.offline = offline
        self.fixtures_dir = Path(fixtures_dir)
        self.max_workers = max_workers

    def _fetch(self, board: Board) -> tuple[Board, Any, str | None]:
        if self.offline:
            path = self.fixtures_dir / f"{board.ats}_{board.slug}.json"
            if not path.exists():
                return board, None, None
            return board, json.loads(path.read_text(encoding="utf-8")), None
        key = DiskCache.make_key(board.ats, board.slug)
        if self.cache is not None:
            cached = self.cache.get(SOURCE, key)
            if cached is not None:
                return board, cached, None
        try:
            payload = get_json(
                self.http,
                board_url(board),
                source=f"{board.ats}:{board.slug}",
                params=board_params(board),
                max_attempts=2,
            )
        except SourceNotFound:
            return board, None, f"{board.name}: board not found ({board.ats}/{board.slug})"
        except SourceError as exc:
            return board, None, f"{board.name}: {exc.message}"
        if self.cache is not None:
            self.cache.set(SOURCE, key, payload)
        return board, payload, None

    def search(
        self,
        *,
        titles: list[str],
        location: str,
        country: str,
        days: int,
        now: datetime | None = None,
    ) -> SearchResult:
        country = country.lower()
        query = f"{' / '.join(titles)} in {location}"
        result = SearchResult(source=SOURCE, query=query)
        boards = [b for b in self.boards if not b.countries or country in b.countries]
        if not boards:
            result.notes.append(f"no company boards configured for country '{country}'")
            return result

        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=days)
        fetched: list[Posting] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for board, payload, error in pool.map(self._fetch, boards):
                if error:
                    result.notes.append(error)
                elif payload is not None:
                    fetched.extend(normalise_board_payload(payload, board))
        if self.offline:
            rebase_dates(fetched, now)  # one shift for all boards keeps their relative ages

        for posting in fetched:
            if not title_matches(posting.title, titles):
                continue
            if not location_matches(posting, location, country):
                continue
            if posting.created and posting.created < cutoff:
                continue
            if posting.currency is None and posting.salary_min:
                posting.currency = currency_for(country)
            posting.source_query = query
            result.postings.append(posting)
        scanned = len(fetched)
        result.notes.insert(0, f"scanned {scanned} openings on {len(boards)} company boards")
        return result
