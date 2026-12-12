"""Graph state.

Fields with a reducer are written by several nodes or several fetches and are
merged. Every other field is simply replaced by the last node that writes it.

Field guide
raw_request        the user's original text
approve_plan       input option: pause for the user to approve the search plan
fatal_error        set when the run cannot continue; the graph ends with a clear message
request            parsed request (role, location, country, seniority, mode, currency)
is_clear           intake verdict that drives the first routing decision
pending_questions  questions shown to the user at the clarify pause
clarifications     question and answer pairs, appended each round
clarify_rounds     number of clarify pauses so far, capped by settings
search_plan        titles, location, date window and target count
plan_approved      set by the optional plan approval pause
messages           tool calling conversation of the fetch agent
postings           all postings fetched so far, deduplicated on merge
fetch_attempts     number of fetch passes, drives the second routing decision
candidate_ids      postings that pass the title and date screen, newest first
search_windows     human readable log of each search pass
batch_results      outputs of parallel analysis batches, appended
stats              all numbers in the brief, computed in Python
insight_drafts     findings with numbers and confidence fixed by Python
outlook_label      hiring outlook chosen by rule
outlook_basis      the facts behind the outlook
brief              final structured output
brief_markdown     the same brief rendered for people
assumptions        defaults the agent applied, shown in run notes
errors             recoverable failures, shown in run notes
models_used        which pool model served each LLM call
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from agent.schemas import (
    QA,
    BatchAnalysis,
    HiringRequest,
    InsightDraft,
    MarketBrief,
    MarketStats,
    Outlook,
    Posting,
    SearchPlan,
)


def merge_postings(left: list[Posting] | None, right: list[Posting] | None) -> list[Posting]:
    """Merge new postings into existing ones, dropping duplicates.

    A posting is a duplicate if its id or its title, company and location key
    was already seen. The first copy wins, so earlier fetches keep priority.
    """
    merged: list[Posting] = []
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    for posting in [*(left or []), *(right or [])]:
        key = posting.dedupe_key
        if posting.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(posting.id)
        seen_keys.add(key)
        merged.append(posting)
    return merged


def merge_unique(left: list[str] | None, right: list[str] | None) -> list[str]:
    """Append strings, keeping order and dropping repeats."""
    out = list(left or [])
    for item in right or []:
        if item not in out:
            out.append(item)
    return out


class ScoutState(TypedDict, total=False):
    raw_request: str
    approve_plan: bool
    fatal_error: str | None
    request: HiringRequest
    is_clear: bool
    pending_questions: list[str]
    clarifications: Annotated[list[QA], operator.add]
    clarify_rounds: int
    search_plan: SearchPlan
    plan_approved: bool
    messages: Annotated[list[AnyMessage], add_messages]
    postings: Annotated[list[Posting], merge_postings]
    fetch_attempts: int
    candidate_ids: list[str]
    search_windows: Annotated[list[str], operator.add]
    batch_results: Annotated[list[BatchAnalysis], operator.add]
    stats: MarketStats
    insight_drafts: list[InsightDraft]
    outlook_label: Outlook
    outlook_basis: str
    brief: MarketBrief
    brief_markdown: str
    assumptions: Annotated[list[str], merge_unique]
    errors: Annotated[list[str], operator.add]
    models_used: Annotated[list[str], merge_unique]


class BatchTask(TypedDict):
    """Payload sent to one analysis batch through the Send API."""

    batch_index: int
    role: str
    postings: list[Posting]
