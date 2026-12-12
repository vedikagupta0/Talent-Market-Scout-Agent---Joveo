"""LangChain tools the fetch agent can call.

Each tool fetches postings, writes them straight into graph state through a
Command, and returns a short summary message for the model to reason over.
The model never sees raw postings, which keeps its context small.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.types import Command
from pydantic import BaseModel, Field

from agent.config import Settings, get_settings
from agent.sources.base import SearchResult
from agent.sources.boards import CompanyBoardsClient, load_boards
from agent.sources.budget import CreditBudget
from agent.sources.cache import DiskCache
from agent.sources.errors import SourceError
from agent.sources.jsearch import PAGE_SIZE, JSearchClient

log = logging.getLogger(__name__)


@dataclass
class Clients:
    jsearch: JSearchClient
    boards: CompanyBoardsClient


def build_clients(settings: Settings) -> Clients:
    cache = DiskCache(settings.cache_dir / "http")
    budget = CreditBudget(
        settings.cache_dir / "jsearch_usage.json",
        source="jsearch",
        monthly_limit=settings.jsearch_monthly_credits,
        per_run_limit=settings.jsearch_max_credits_per_run,
    )
    key = settings.jsearch_api_key.get_secret_value() if settings.jsearch_api_key else None
    return Clients(
        jsearch=JSearchClient(
            api_key=key,
            budget=budget,
            cache=cache,
            offline=settings.offline,
            fixtures_dir=settings.fixtures_dir / "jsearch",
        ),
        boards=CompanyBoardsClient(
            boards=load_boards(
                settings.fixtures_dir / "company_boards.yaml"
                if settings.offline
                else settings.company_boards_file
            ),
            cache=DiskCache(settings.cache_dir / "http", ttl_seconds=6 * 3600),
            offline=settings.offline,
            fixtures_dir=settings.fixtures_dir / "boards",
        ),
    )


_factory: Callable[[], Clients] | None = None


def set_clients_factory(factory: Callable[[], Clients] | None) -> None:
    """Swap clients, for tests and offline demos."""
    global _factory
    _factory = factory
    _default_clients.cache_clear()


@lru_cache(maxsize=1)
def _default_clients() -> Clients:
    return build_clients(get_settings())


def get_clients() -> Clients:
    return _factory() if _factory else _default_clients()


def _run_id(config: RunnableConfig | None) -> str:
    return str(((config or {}).get("configurable") or {}).get("thread_id") or "default")


def _summary(result: SearchResult, header: str) -> str:
    postings = result.postings
    with_pay = sum(1 for p in postings if p.has_disclosed_pay)
    lines = [
        header,
        f"postings returned: {len(postings)}",
        f"postings with disclosed pay: {with_pay}",
        f"credits used: {result.credits_used}"
        + (" (served from cache)" if result.from_cache else ""),
    ]
    if postings:
        titles = sorted({p.title for p in postings})[:8]
        lines.append("sample titles: " + "; ".join(titles))
    lines += [f"note: {n}" for n in result.notes]
    return "\n".join(lines)


def _command(
    result: SearchResult | None,
    *,
    tool_call_id: str,
    header: str,
    window: str,
    error: str | None = None,
) -> Command:
    if error is not None:
        return Command(
            update={
                "errors": [error],
                "search_windows": [f"{window}: failed"],
                "messages": [ToolMessage(f"{header}\nerror: {error}", tool_call_id=tool_call_id)],
            }
        )
    assert result is not None
    if any(note.startswith("offline") for note in result.notes) or get_settings().offline:
        window = f"OFFLINE synthetic data, not live: {window}"
    return Command(
        update={
            "postings": result.postings,
            "search_windows": [f"{window}: {len(result.postings)} postings"],
            "messages": [ToolMessage(_summary(result, header), tool_call_id=tool_call_id)],
        }
    )


class JSearchArgs(BaseModel):
    title: str = Field(description="One job title to search, e.g. 'Data Analyst'")
    location: str = Field(description="City, region or country, e.g. 'Bangalore'")
    country: str = Field(description="Two letter country code, e.g. 'in' or 'us'")
    days: int = Field(default=7, ge=1, le=90, description="Only postings from the last N days")
    max_postings: int = Field(
        default=50, ge=10, le=200, description="Postings wanted; each 10 costs one credit"
    )
    remote_only: bool = False


@tool("search_job_postings", args_schema=JSearchArgs)
def search_job_postings(
    title: str,
    location: str,
    country: str,
    days: int = 7,
    max_postings: int = 50,
    remote_only: bool = False,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
    config: RunnableConfig,
) -> Command:
    """Search live job postings across job boards via Google for Jobs (JSearch).

    Broad market coverage for any role, including LinkedIn, Indeed and Naukri
    listings. Costs one credit per 10 postings, so call it once per distinct
    title variant and size max_postings to what the analysis needs.
    """
    pages = -(-max_postings // PAGE_SIZE)
    window = f"jsearch '{title}' in {location} ({country}), last {days} days"
    header = f"search_job_postings: {title} in {location}"
    try:
        result = get_clients().jsearch.search(
            title=title,
            location=location,
            country=country,
            days=days,
            pages=pages,
            run_id=_run_id(config),
            remote_only=remote_only,
        )
    except SourceError as exc:
        log.warning("jsearch failed: %s", exc)
        return _command(
            None, tool_call_id=tool_call_id, header=header, window=window, error=str(exc)
        )
    return _command(result, tool_call_id=tool_call_id, header=header, window=window)


class BoardsArgs(BaseModel):
    titles: list[str] = Field(
        min_length=1, max_length=6, description="Title variants, e.g. ['Data Analyst']"
    )
    location: str
    country: str = Field(description="Two letter country code")
    days: int = Field(default=30, ge=1, le=90)


@tool("search_company_boards", args_schema=BoardsArgs)
def search_company_boards(
    titles: list[str],
    location: str,
    country: str,
    days: int = 30,
    *,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Search official career pages of a curated list of companies (Greenhouse,
    Lever, Ashby). Free and full descriptions, but only covers listed companies,
    mostly tech employers. Best for software, data and product roles; adds
    little for non tech roles.
    """
    window = f"company boards {titles} in {location} ({country}), last {days} days"
    header = f"search_company_boards: {', '.join(titles)} in {location}"
    try:
        result = get_clients().boards.search(
            titles=titles, location=location, country=country, days=days
        )
    except SourceError as exc:
        return _command(
            None, tool_call_id=tool_call_id, header=header, window=window, error=str(exc)
        )
    return _command(result, tool_call_id=tool_call_id, header=header, window=window)


JOB_TOOLS = [search_job_postings, search_company_boards]
