"""Batched analysis: postings are split by token budget and labelled in parallel.

Each batch is sent to its own analyse_batch node through the Send API. A batch
that is too large for the model is split in half and retried; a batch that
fails on every model is recorded and the run continues with the rest.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.types import Send

from agent.analysis.market import build_insights, compute_market_stats, decide_outlook
from agent.config import get_settings
from agent.llm.errors import ContextTooLarge, LLMError
from agent.llm.prompts import EXTRACT_SYSTEM, estimate_tokens, extract_messages, posting_block
from agent.nodes.common import pool
from agent.nodes.fetch import route_after_screen
from agent.schemas import BatchAnalysis, BatchExtraction, Posting, PostingExtraction
from agent.state import BatchTask, ScoutState

log = logging.getLogger(__name__)

OUTPUT_TOKENS_PER_POSTING = 60
MIN_SPLIT_SIZE = 1


def make_batches(
    postings: list[Posting], *, token_budget: int, max_size: int
) -> list[list[Posting]]:
    """Greedy packing: add postings while the estimated tokens fit the budget."""
    overhead = estimate_tokens(EXTRACT_SYSTEM) + 50
    batches: list[list[Posting]] = []
    current: list[Posting] = []
    used = overhead
    for posting in postings:
        cost = estimate_tokens(posting_block(posting)) + OUTPUT_TOKENS_PER_POSTING
        if current and (used + cost > token_budget or len(current) >= max_size):
            batches.append(current)
            current, used = [], overhead
        current.append(posting)
        used += cost
    if current:
        batches.append(current)
    return batches


def _candidates(state: ScoutState) -> list[Posting]:
    by_id = {p.id: p for p in state.get("postings", [])}
    return [by_id[i] for i in state.get("candidate_ids", []) if i in by_id]


def after_screen(state: ScoutState) -> str | list[Send]:
    """Second routing decision, then fan out one Send per batch."""
    if route_after_screen(state) == "broaden":
        return "broaden"
    settings = get_settings()
    batches = make_batches(
        _candidates(state),
        token_budget=settings.llm_batch_token_budget,
        max_size=settings.batch_max_postings,
    )
    if not batches:
        return "aggregate"
    role = state["request"].role or state["search_plan"].title_variants[0]
    return [
        Send("analyse_batch", BatchTask(batch_index=i, role=role, postings=batch))
        for i, batch in enumerate(batches)
    ]


def _extract(role: str, postings: list[Posting]) -> tuple[list[PostingExtraction], list[str]]:
    """Label postings, splitting the batch when the prompt is too large."""
    try:
        result, model = pool().structured(
            BatchExtraction, extract_messages(role, postings), task="extract"
        )
    except ContextTooLarge:
        if len(postings) <= MIN_SPLIT_SIZE:
            raise
        half = len(postings) // 2
        left, models_a = _extract(role, postings[:half])
        right, models_b = _extract(role, postings[half:])
        return left + right, models_a + models_b
    wanted = {p.id for p in postings}
    seen: set[str] = set()
    items = []
    for item in result.items:
        if item.posting_id in wanted and item.posting_id not in seen:
            seen.add(item.posting_id)
            items.append(item)
    return items, [model]


def analyse_batch_node(task: BatchTask) -> dict[str, Any]:
    postings = task["postings"]
    ids = [p.id for p in postings]
    index = task["batch_index"]
    try:
        items, models = _extract(task["role"], postings)
    except LLMError as exc:
        log.warning("batch %d failed: %s", index, exc)
        return {
            "batch_results": [BatchAnalysis(batch_index=index, posting_ids=ids, error=str(exc))],
            "errors": [f"Batch {index + 1} ({len(ids)} postings) could not be analysed: {exc}"],
        }
    missing = len(ids) - len(items)
    update: dict[str, Any] = {
        "batch_results": [
            BatchAnalysis(
                batch_index=index,
                posting_ids=ids,
                extractions=items,
                model=", ".join(dict.fromkeys(models)),
            )
        ],
        "models_used": models,
    }
    if missing:
        update["errors"] = [f"Batch {index + 1}: model skipped {missing} of {len(ids)} postings"]
    return update


def aggregate_node(state: ScoutState) -> dict[str, Any]:
    plan = state["search_plan"]
    request = state["request"]
    candidates = _candidates(state)
    extractions = [e for b in state.get("batch_results", []) for e in b.extractions]
    stats = compute_market_stats(candidates, extractions, currency=request.currency)
    outlook = decide_outlook(stats)
    notes = []
    unanalysed = len(candidates) - stats.postings_analysed
    if unanalysed:
        noun = "posting" if unanalysed == 1 else "postings"
        notes.append(f"{unanalysed} {noun} could not be analysed and are left out of the counts")
    settings = get_settings()
    if stats.postings_relevant < settings.min_relevant_postings:
        notes.append(
            f"Only {stats.postings_relevant} relevant postings were found after "
            f"{state.get('fetch_attempts', 1)} search passes; findings are directional"
        )
    return {
        "stats": stats,
        "insight_drafts": build_insights(stats, candidates, days=plan.max_days_old),
        "outlook_label": outlook.label,
        "outlook_basis": outlook.basis,
        "assumptions": notes,
    }
