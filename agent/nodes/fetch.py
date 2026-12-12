"""Gathering postings: the tool calling agent, screening and broadening.

start_fetch -> fetch_agent <-> tools -> screen --(enough?)--> analyse
                    ^                       |
                    +------ broaden <-------+ too few and retries left

The model decides which tools to call, with which titles and sizes. Python
pins the location, country and date window to the approved plan, caps the
number of calls, and falls back to a direct search if the model is unavailable.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.messages import AIMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from agent.config import get_settings
from agent.llm.errors import LLMError
from agent.llm.prompts import broaden_messages, fetch_messages
from agent.nodes.common import pool
from agent.schemas import HiringRequest, Posting, SearchPlan
from agent.sources.errors import SourceError
from agent.sources.jsearch import PAGE_SIZE
from agent.state import ScoutState
from agent.tools import JOB_TOOLS, get_clients

log = logging.getLogger(__name__)

MAX_AGENT_TURNS = 3
MAX_CALLS_PER_TURN = 6
MAX_POSTINGS_PER_CALL = 100
DAYS_LADDER = (7, 14, 30)
DATE_SLACK_DAYS = 2

_GENERIC = {
    "senior",
    "sr",
    "junior",
    "jr",
    "lead",
    "principal",
    "staff",
    "associate",
    "ii",
    "iii",
    "i",
    "iv",
    "head",
    "of",
    "and",
    "the",
    "a",
    "an",
    "in",
    "for",
    "with",
    "to",
}


def _run_id(config: RunnableConfig | None) -> str:
    return str(((config or {}).get("configurable") or {}).get("thread_id") or "default")


# Start of each fetch pass


def start_fetch_node(state: ScoutState) -> dict[str, Any]:
    plan: SearchPlan = state["search_plan"]
    request: HiringRequest = state["request"]
    attempt = state.get("fetch_attempts", 0) + 1
    return {
        "fetch_attempts": attempt,
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *fetch_messages(plan, role=request.role or plan.title_variants[0]),
        ],
    }


# Tool calling agent


def _pin_calls(message: AIMessage, plan: SearchPlan, seen: set[str]) -> AIMessage:
    """Keep the model's choices but hold every call to the approved plan."""
    kept = []
    for call in message.tool_calls:
        args = dict(call.get("args") or {})
        args["location"] = plan.location
        args["country"] = plan.country
        args["days"] = plan.max_days_old
        if call["name"] == "search_job_postings":
            args["max_postings"] = max(
                10, min(int(args.get("max_postings") or 50), MAX_POSTINGS_PER_CALL)
            )
            if not args.get("title"):
                continue
            key = f"j|{args['title'].lower()}"
        elif call["name"] == "search_company_boards":
            titles = args.get("titles") or plan.title_variants
            args["titles"] = titles[:6] if isinstance(titles, list) else [str(titles)]
            key = "b|" + "|".join(sorted(t.lower() for t in args["titles"]))
        else:
            continue
        if key in seen:
            continue
        seen.add(key)
        kept.append({**call, "args": args})
        if len(kept) >= MAX_CALLS_PER_TURN:
            break
    return AIMessage(content=message.content, tool_calls=kept, id=message.id)


def _calls_so_far(state: ScoutState) -> set[str]:
    seen: set[str] = set()
    for msg in state.get("messages", []):
        for call in getattr(msg, "tool_calls", None) or []:
            args = call.get("args") or {}
            if call["name"] == "search_job_postings" and args.get("title"):
                seen.add(f"j|{args['title'].lower()}")
            elif call["name"] == "search_company_boards":
                seen.add("b|" + "|".join(sorted(t.lower() for t in args.get("titles") or [])))
    return seen


def _turns(state: ScoutState) -> int:
    return sum(1 for m in state.get("messages", []) if isinstance(m, AIMessage))


def direct_search(plan: SearchPlan, run_id: str) -> dict[str, Any]:
    """Search every planned title without the model. Used when the model fails."""
    clients = get_clients()
    postings: list[Posting] = []
    windows: list[str] = []
    errors: list[str] = []
    share = max(10, plan.target_postings // max(1, len(plan.title_variants)))
    for title in plan.title_variants:
        try:
            result = clients.jsearch.search(
                title=title,
                location=plan.location,
                country=plan.country,
                days=plan.max_days_old,
                pages=-(-min(share, MAX_POSTINGS_PER_CALL) // PAGE_SIZE),
                run_id=run_id,
            )
        except SourceError as exc:
            errors.append(str(exc))
            windows.append(f"jsearch '{title}': failed")
            continue
        postings.extend(result.postings)
        windows.append(
            f"jsearch '{title}' in {plan.location}, last {plan.max_days_old} days: "
            f"{len(result.postings)} postings"
        )
    try:
        boards = clients.boards.search(
            titles=plan.title_variants,
            location=plan.location,
            country=plan.country,
            days=plan.max_days_old,
        )
        postings.extend(boards.postings)
        windows.append(f"company boards: {len(boards.postings)} postings")
    except SourceError as exc:
        errors.append(str(exc))
    if get_settings().offline:
        windows = [f"OFFLINE synthetic data, not live: {w}" for w in windows]
    return {"postings": postings, "search_windows": windows, "errors": errors}


def fetch_agent_node(state: ScoutState, config: RunnableConfig) -> dict[str, Any]:
    plan: SearchPlan = state["search_plan"]
    turns = _turns(state)
    try:
        reply, model = pool().with_tools(JOB_TOOLS, state["messages"], task="fetch")
    except LLMError as exc:
        log.warning("fetch agent unavailable, searching directly: %s", exc)
        update = direct_search(plan, _run_id(config)) if turns == 0 else {}
        return {
            **update,
            "messages": [AIMessage(content="Search finished without the model.")],
            "errors": [*update.get("errors", []), f"Fetch agent unavailable ({exc})"],
        }

    pinned = _pin_calls(reply, plan, _calls_so_far(state))
    if turns == 0 and not pinned.tool_calls:
        # The model answered without searching. Search directly instead.
        update = direct_search(plan, _run_id(config))
        return {
            **update,
            "messages": [AIMessage(content="Model made no tool calls; searched directly.")],
            "models_used": [model],
        }
    return {"messages": [pinned], "models_used": [model]}


def route_after_agent(state: ScoutState) -> str:
    last = state["messages"][-1] if state.get("messages") else None
    if isinstance(last, AIMessage) and last.tool_calls and _turns(state) <= MAX_AGENT_TURNS:
        return "tools"
    return "screen"


# Screening and the second routing decision

_TOKEN = re.compile(r"[a-z0-9+#]+")


def _core_tokens(title: str) -> list[str]:
    return [t for t in _TOKEN.findall(title.lower()) if t not in _GENERIC]


def _token_hit(token: str, words: list[str]) -> bool:
    stem = token[:5]
    return any(w == token or (len(stem) >= 4 and w.startswith(stem)) for w in words)


def likely_relevant(title: str, variants: list[str]) -> bool:
    """Cheap title screen. The LLM makes the final relevance call during analysis."""
    words = _TOKEN.findall(title.lower())
    for variant in variants:
        core = _core_tokens(variant)
        if core and all(_token_hit(t, words) for t in core):
            return True
    return False


def screen_node(state: ScoutState) -> dict[str, Any]:
    settings = get_settings()
    plan: SearchPlan = state["search_plan"]
    request: HiringRequest = state["request"]
    variants = list({*plan.title_variants, request.role or ""} - {""})
    cutoff = datetime.now(timezone.utc) - timedelta(days=plan.max_days_old + DATE_SLACK_DAYS)

    kept: list[Posting] = []
    too_old = off_title = 0
    for posting in state.get("postings", []):
        if posting.created is not None and posting.created < cutoff:
            too_old += 1
            continue
        if not likely_relevant(posting.title, variants):
            off_title += 1
            continue
        kept.append(posting)
    far_past = datetime.min.replace(tzinfo=timezone.utc)
    kept.sort(key=lambda p: p.created or far_past, reverse=True)
    trimmed = max(0, len(kept) - settings.max_postings)
    kept = kept[: settings.max_postings]

    note = (
        f"Pass {state.get('fetch_attempts', 1)}: {len(state.get('postings', []))} unique postings, "
        f"{len(kept)} kept after screening ({off_title} off title, {too_old} outside the window"
        + (f", {trimmed} beyond the {settings.max_postings} cap" if trimmed else "")
        + ")"
    )
    return {"candidate_ids": [p.id for p in kept], "search_windows": [note]}


def route_after_screen(state: ScoutState) -> str:
    settings = get_settings()
    found = len(state.get("candidate_ids", []))
    if found >= settings.min_relevant_postings:
        return "analyse"
    if state.get("fetch_attempts", 1) <= settings.max_fetch_retries:
        return "broaden"
    return "analyse"


# Broadening


def _next_days(current: int, attempt: int) -> int:
    floor = DAYS_LADDER[min(attempt, len(DAYS_LADDER) - 1)]
    return max(current, floor)


def broaden_node(state: ScoutState) -> dict[str, Any]:
    settings = get_settings()
    plan: SearchPlan = state["search_plan"]
    request: HiringRequest = state["request"]
    attempt = state.get("fetch_attempts", 1)
    found = len(state.get("candidate_ids", []))
    errors: list[str] = []
    try:
        wider, model = pool().structured(
            SearchPlan,
            broaden_messages(
                plan, attempt=attempt, found=found, wanted=settings.min_relevant_postings
            ),
            task="broaden",
        )
        models = [model]
    except LLMError as exc:
        errors.append(f"Broadening model unavailable, widened by rule ({exc})")
        wider, models = plan, []

    titles = list(dict.fromkeys([*plan.title_variants, *wider.title_variants]))[:6]
    days = _next_days(max(wider.max_days_old, plan.max_days_old), attempt)
    location = wider.location or plan.location
    if attempt >= 2 and location == plan.location and wider is plan:
        location = request.country or plan.country  # last resort: the whole country
    widened = SearchPlan(
        title_variants=titles,
        location=location,
        country=plan.country,
        max_days_old=min(days, 30),
        target_postings=plan.target_postings,
        rationale=wider.rationale or plan.rationale,
    )
    changes = []
    if widened.max_days_old != plan.max_days_old:
        changes.append(f"window {plan.max_days_old} to {widened.max_days_old} days")
    added = [t for t in widened.title_variants if t not in plan.title_variants]
    if added:
        changes.append("added titles " + ", ".join(added))
    if widened.location != plan.location:
        changes.append(f"area {plan.location} to {widened.location}")
    summary = f"Only {found} relevant postings after pass {attempt}; widened the search: " + (
        "; ".join(changes) or "no change possible"
    )
    return {
        "search_plan": widened,
        "assumptions": [summary],
        "errors": errors,
        "models_used": models,
    }
