"""Long term memory across runs, kept in a LangGraph Store.

Two namespaces per user:
  ("users", <user>, "preferences")  usual country and currency, learned from runs
  ("users", <user>, "briefs")       a small snapshot of each brief, by role and place

Preferences help resolve future requests ("Hyderabad" means India for this user).
Snapshots let a new brief say what changed since the last one for the same role.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from agent.analysis.fmt import money

DEFAULT_USER = "default"


def user_id(config: RunnableConfig | None) -> str:
    raw = str(((config or {}).get("configurable") or {}).get("user_id") or DEFAULT_USER)
    return re.sub(r"[^a-z0-9_.@-]+", "_", raw.strip().lower())[:64] or DEFAULT_USER


def _prefs_ns(user: str) -> tuple[str, ...]:
    return ("users", user, "preferences")


def _briefs_ns(user: str) -> tuple[str, ...]:
    return ("users", user, "briefs")


def brief_key(role: str, location: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", f"{role} {location}".lower()).strip("_")


def load_preferences(store: BaseStore | None, user: str) -> dict[str, Any]:
    if store is None:
        return {}
    item = store.get(_prefs_ns(user), "profile")
    return dict(item.value) if item else {}


def save_preferences(
    store: BaseStore | None, user: str, *, country: str | None, currency: str | None
) -> None:
    if store is None or not (country or currency):
        return
    current = load_preferences(store, user)
    if country:
        current["country"] = country
    if currency:
        current["currency"] = currency
    current["updated"] = datetime.now(timezone.utc).isoformat()
    store.put(_prefs_ns(user), "profile", current)


def snapshot(brief: Any, stats: Any) -> dict[str, Any]:
    salary = stats.salary if stats is not None else None
    return {
        "generated_at": brief.generated_at.isoformat(),
        "role": brief.role,
        "location": brief.location,
        "postings_relevant": stats.postings_relevant if stats is not None else 0,
        "employer_count": stats.employer_count if stats is not None else 0,
        "median_pay": salary.median if salary and salary.median else None,
        "currency": salary.currency if salary else None,
        "outlook": brief.outlook.label.value,
        "top_skills": [s.skill for s in (stats.skills[:5] if stats is not None else [])],
    }


def previous_snapshot(store: BaseStore | None, user: str, role: str, location: str) -> dict | None:
    if store is None:
        return None
    item = store.get(_briefs_ns(user), brief_key(role, location))
    return dict(item.value) if item else None


def save_snapshot(store: BaseStore | None, user: str, snap: dict[str, Any]) -> None:
    if store is not None:
        store.put(_briefs_ns(user), brief_key(snap["role"], snap["location"]), snap)


def _change(before: float, after: float) -> str:
    if before == 0:
        return "new"
    delta = (after - before) / before * 100
    return f"{delta:+.0f}%"


def compare(prev: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Plain statements of what changed. Every number comes from the two snapshots."""
    lines = []
    a, b = prev.get("postings_relevant", 0), current.get("postings_relevant", 0)
    lines.append(f"Relevant postings {a} to {b} ({_change(a, b)})")
    pa, pb = prev.get("median_pay"), current.get("median_pay")
    same_currency = prev.get("currency") == current.get("currency") and current.get("currency")
    if pa and pb and same_currency:
        cur = current["currency"]
        lines.append(f"Median annual pay {money(pa, cur)} to {money(pb, cur)} ({_change(pa, pb)})")
    if prev.get("outlook") and prev.get("outlook") != current.get("outlook"):
        lines.append(f"Hiring outlook moved from {prev['outlook']} to {current['outlook']}")
    new_skills = [s for s in current.get("top_skills", []) if s not in prev.get("top_skills", [])]
    if new_skills:
        lines.append("New in the top skills: " + ", ".join(new_skills))
    return lines


def open_persistent(folder: Path) -> tuple[Any, BaseStore]:
    """SQLite backed checkpointer and store, so runs and memory survive restarts."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.store.sqlite import SqliteStore

    from agent.graph import checkpoint_serializer

    folder.mkdir(parents=True, exist_ok=True)
    saver_conn = sqlite3.connect(folder / "checkpoints.db", check_same_thread=False)
    store_conn = sqlite3.connect(
        folder / "memory.db", check_same_thread=False, isolation_level=None
    )
    saver = SqliteSaver(saver_conn, serde=checkpoint_serializer())
    saver.setup()
    store = SqliteStore(store_conn)
    store.setup()
    return saver, store
