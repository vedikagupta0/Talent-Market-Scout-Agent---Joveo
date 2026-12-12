"""JSearch client (Google for Jobs, by OpenWeb Ninja).

Billing: one credit per page of up to 10 jobs. Cached responses cost nothing.
The budget guard is checked before every live call.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from agent.schemas import Posting
from agent.sources.base import SearchResult, rebase_dates
from agent.sources.budget import CreditBudget
from agent.sources.cache import DiskCache
from agent.sources.errors import SourceAuthError, SourceUnavailable
from agent.sources.geo import currency_for
from agent.sources.http import build_client, get_json

log = logging.getLogger(__name__)

SOURCE = "jsearch"
DEFAULT_BASE_URL = "https://api.openwebninja.com/jsearch"
PAGE_SIZE = 10
MAX_PAGES_PER_CALL = 20


def date_posted_for(days: int) -> str:
    """Map a day window to the closest JSearch date filter that covers it."""
    if days <= 1:
        return "today"
    if days <= 3:
        return "3days"
    if days <= 7:
        return "week"
    if days <= 31:
        return "month"
    return "all"


def build_query(title: str, location: str) -> str:
    """JSearch matches best with the location written into the query text."""
    return f"{title.strip()} in {location.strip()}"


def _float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _parse_created(item: dict[str, Any]) -> datetime | None:
    raw = item.get("job_posted_at_datetime_utc")
    if isinstance(raw, str) and raw:
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            pass
    stamp = item.get("job_posted_at_timestamp")
    if isinstance(stamp, (int, float)) and stamp > 0:
        return datetime.fromtimestamp(stamp, tz=timezone.utc)
    return None


def normalise_job(item: dict[str, Any], *, country: str, query: str) -> Posting | None:
    job_id = item.get("job_id")
    title = (item.get("job_title") or "").strip()
    if not job_id or not title:
        return None
    parts = [item.get("job_city"), item.get("job_state"), item.get("job_country")]
    location = ", ".join(p for p in parts if p) or item.get("job_location")
    period = item.get("job_salary_period")
    return Posting(
        id=f"{SOURCE}:{job_id}",
        title=title,
        company=item.get("employer_name"),
        location=location,
        description=item.get("job_description") or "",
        created=_parse_created(item),
        url=item.get("job_apply_link") or item.get("job_google_link"),
        salary_min=_float_or_none(item.get("job_min_salary")),
        salary_max=_float_or_none(item.get("job_max_salary")),
        salary_period_raw=str(period).upper() if period else None,
        salary_text=item.get("job_salary_string") or None,
        currency=item.get("job_salary_currency") or currency_for(country),
        employment_type=item.get("job_employment_type"),
        is_remote=item.get("job_is_remote"),
        source=SOURCE,
        publisher=item.get("job_publisher"),
        source_query=query,
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


class JSearchClient:
    def __init__(
        self,
        *,
        api_key: str | None,
        budget: CreditBudget,
        cache: DiskCache | None = None,
        http: httpx.Client | None = None,
        base_url: str | None = None,
        offline: bool = False,
        fixtures_dir: Path = Path("fixtures/jsearch"),
    ) -> None:
        self.api_key = api_key
        self.budget = budget
        self.cache = cache
        self.http = http or build_client()
        self.base_url = (base_url or os.getenv("JSEARCH_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.offline = offline
        self.fixtures_dir = Path(fixtures_dir)

    def search(
        self,
        *,
        title: str,
        location: str,
        country: str,
        days: int,
        pages: int,
        run_id: str,
        remote_only: bool = False,
    ) -> SearchResult:
        query = build_query(title, location)
        pages = max(1, min(pages, MAX_PAGES_PER_CALL))
        params: dict[str, Any] = {
            "query": query,
            "country": country.lower(),
            "date_posted": date_posted_for(days),
            "page": 1,
            "num_pages": pages,
        }
        if remote_only:
            params["work_from_home"] = "true"

        if self.offline:
            return self._from_fixture(query=query, country=country)

        key = DiskCache.make_key(SOURCE, params)
        if self.cache is not None:
            cached = self.cache.get(SOURCE, key)
            if cached is not None:
                result = self._to_result(cached, query=query, country=country, credits=0)
                result.from_cache = True
                return result

        if not self.api_key:
            raise SourceAuthError(SOURCE, "JSEARCH_API_KEY is not set")

        granted = self.budget.allowance(run_id, pages)
        result_notes = []
        if granted < pages:
            result_notes.append(f"budget allowed {granted} of {pages} pages")
            params["num_pages"] = granted

        payload = get_json(
            self.http,
            f"{self.base_url}/search",
            source=SOURCE,
            params=params,
            headers={"x-api-key": self.api_key},
        )
        # Charge the pages requested, not the pages returned, so the guard errs safe.
        self.budget.spend(run_id, params["num_pages"])

        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise SourceUnavailable(SOURCE, "unexpected response shape")
        if self.cache is not None:
            self.cache.set(SOURCE, key, payload)

        result = self._to_result(payload, query=query, country=country, credits=params["num_pages"])
        result.notes.extend(result_notes)
        return result

    def _to_result(self, payload: dict, *, query: str, country: str, credits: int) -> SearchResult:
        postings = []
        skipped = 0
        for item in payload.get("data") or []:
            posting = normalise_job(item, country=country, query=query)
            if posting is None:
                skipped += 1
            else:
                postings.append(posting)
        result = SearchResult(source=SOURCE, query=query, postings=postings, credits_used=credits)
        if skipped:
            result.notes.append(f"skipped {skipped} items without id or title")
        return result

    def _from_fixture(self, *, query: str, country: str) -> SearchResult:
        candidates = [
            self.fixtures_dir / f"{_slug(query)}_{country.lower()}.json",
            self.fixtures_dir / f"default_{country.lower()}.json",
        ]
        for path in candidates:
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                result = self._to_result(payload, query=query, country=country, credits=0)
                rebase_dates(result.postings)
                result.notes.append(f"offline fixture {path.name}")
                return result
        return SearchResult(source=SOURCE, query=query, notes=["offline: no fixture matched"])
