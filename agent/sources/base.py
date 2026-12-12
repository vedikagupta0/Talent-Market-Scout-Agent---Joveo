"""Shared result type for job sources."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent.schemas import Posting


@dataclass
class SearchResult:
    source: str
    query: str
    postings: list[Posting] = field(default_factory=list)
    credits_used: int = 0
    from_cache: bool = False
    notes: list[str] = field(default_factory=list)
