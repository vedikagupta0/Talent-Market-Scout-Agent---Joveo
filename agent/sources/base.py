"""Shared result type for job sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from agent.schemas import Posting


@dataclass
class SearchResult:
    source: str
    query: str
    postings: list[Posting] = field(default_factory=list)
    credits_used: int = 0
    from_cache: bool = False
    notes: list[str] = field(default_factory=list)


def rebase_dates(postings: list[Posting], now: datetime | None = None) -> None:
    """Shift recorded posting dates so the newest one is now.

    Offline fixtures are recorded on a fixed day; without this the date window
    would drop them all a week later. Only used in offline mode.
    """
    dated = [p.created for p in postings if p.created is not None]
    if not dated:
        return
    offset = (now or datetime.now(timezone.utc)) - max(dated)
    for posting in postings:
        if posting.created is not None:
            posting.created = posting.created + offset
