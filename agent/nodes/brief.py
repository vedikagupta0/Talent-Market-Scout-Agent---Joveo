"""Writing the brief, checking its numbers, and rendering it."""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore

from agent.analysis.market import build_recommendations
from agent.config import get_settings
from agent.llm.errors import LLMError
from agent.llm.prompts import numbers_in, write_messages
from agent.memory import (
    compare,
    previous_snapshot,
    save_preferences,
    save_snapshot,
    snapshot,
    user_id,
)
from agent.nodes.common import pool
from agent.render import brief_to_markdown
from agent.schemas import (
    BriefNarrative,
    EvidencePosting,
    HiringOutlook,
    Insight,
    InsightDraft,
    InsightWording,
    MarketBrief,
    RunNotes,
)
from agent.state import ScoutState

log = logging.getLogger(__name__)


def template_narrative(
    drafts: list[InsightDraft], *, role: str, location: str, outlook: str, basis: str
) -> BriefNarrative:
    """Narrative built from the facts alone. Used when the model fails the number check."""
    lead = drafts[0].fact if drafts else f"No relevant postings were found for {role}"
    pay = next((d.fact for d in drafts if d.id == "pay_range"), None)
    summary = f"{lead}. " + (f"{pay}. " if pay else "") + f"Hiring outlook: {outlook}."
    return BriefNarrative(
        summary=summary,
        insights=[InsightWording(id=d.id, text=d.fact + ".") for d in drafts],
        job_title=role,
        outlook_reason=basis[:1].upper() + basis[1:] + ".",
    )


def check_numbers(
    narrative: BriefNarrative, drafts: list[InsightDraft], *, basis: str, allowed_text: str
) -> list[str]:
    """Every number the writer used must come from the facts it was given."""
    facts = {d.id: numbers_in(d.fact) for d in drafts}
    every_fact = set().union(*facts.values()) if facts else set()
    context = numbers_in(allowed_text) | numbers_in(basis)
    problems = []
    for wording in narrative.insights:
        extra = numbers_in(wording.text) - facts.get(wording.id, set()) - context
        if extra:
            problems.append(f"insight {wording.id} uses {sorted(extra)} not in its fact")
    extra = numbers_in(narrative.summary) - every_fact - context
    if extra:
        problems.append(f"summary uses {sorted(extra)} not in any fact")
    extra = numbers_in(narrative.outlook_reason) - numbers_in(basis) - context
    if extra:
        problems.append(f"outlook_reason uses {sorted(extra)} not in the basis")
    return problems


def _merge(narrative: BriefNarrative, drafts: list[InsightDraft]) -> list[Insight]:
    """One insight per draft, in draft order. Missing wordings fall back to the fact."""
    by_id = {w.id: w.text for w in narrative.insights}
    return [
        Insight(
            dimension=d.dimension,
            text=by_id.get(d.id) or d.fact + ".",
            confidence=d.confidence,
            posting_count=d.posting_count,
            posting_ids=d.posting_ids,
        )
        for d in drafts
    ]


def write_brief_node(
    state: ScoutState, config: RunnableConfig, *, store: BaseStore
) -> dict[str, Any]:
    request = state["request"]
    plan = state["search_plan"]
    drafts: list[InsightDraft] = state.get("insight_drafts", [])
    stats = state["stats"]
    label = state["outlook_label"]
    basis = state["outlook_basis"]
    role = request.role or plan.title_variants[0]
    location = request.location or plan.location
    relevant = set(stats.relevant_posting_ids)
    postings = [p for p in state.get("postings", []) if p.id in relevant]
    titles = [t for t, _ in Counter(p.title for p in postings).most_common(15)]
    allowed_text = f"{role} {location} {' '.join(titles)}"

    notes: list[str] = []
    models: list[str] = []
    messages = write_messages(
        request=request,
        drafts=drafts,
        outlook_label=label.value,
        outlook_basis=basis,
        sample_titles=titles,
    )
    narrative = None
    for attempt in range(2):
        try:
            candidate, model = pool().structured(
                BriefNarrative, messages, task="write", use_cache=attempt == 0
            )
        except LLMError as exc:
            notes.append(f"Writer model unavailable; brief text built from the facts ({exc})")
            break
        models.append(model)
        problems = check_numbers(candidate, drafts, basis=basis, allowed_text=allowed_text)
        if not problems:
            narrative = candidate
            break
        log.warning("number check failed: %s", problems)
        messages = [
            *messages,
            HumanMessage(
                "Your text used numbers that are not in the facts: "
                + "; ".join(problems)
                + ". Rewrite using only the numbers given, exactly as written."
            ),
        ]
    if narrative is None:
        if models:
            notes.append("Number check failed twice; brief text built from the facts instead")
        narrative = template_narrative(
            drafts, role=role, location=location, outlook=label.value, basis=basis
        )

    evidence = [
        EvidencePosting(
            id=p.id,
            title=p.title,
            company=p.company,
            location=p.location,
            posted=p.created,
            url=p.url,
            source=p.source,
            publisher=p.publisher,
        )
        for p in sorted(
            postings,
            key=lambda p: p.created or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )
    ]
    brief = MarketBrief(
        role=role,
        location=location,
        generated_at=datetime.now(timezone.utc),
        summary=narrative.summary,
        insights=_merge(narrative, drafts),
        recommendations=build_recommendations(stats, narrative.job_title or role),
        outlook=HiringOutlook(label=label, reason=narrative.outlook_reason),
        run_notes=RunNotes(
            data_source="offline (synthetic test data)" if get_settings().offline else "live",
            # Plain dicts: robust to state objects created by an earlier copy of the class,
            # for example after a dev server reloads modules mid run.
            questions_and_answers=[
                qa.model_dump() if hasattr(qa, "model_dump") else qa
                for qa in state.get("clarifications", [])
            ],
            postings_fetched=stats.postings_fetched,
            postings_analysed=stats.postings_analysed,
            fetch_attempts=state.get("fetch_attempts", 0),
            search_windows=state.get("search_windows", []),
            assumptions=[*state.get("assumptions", []), *notes],
            errors=state.get("errors", []),
            models_used=list(dict.fromkeys([*state.get("models_used", []), *models])),
        ),
        evidence=evidence,
    )
    previous = previous_snapshot(store, user_id(config), role, location)
    if previous:
        brief.since_last = compare(previous, snapshot(brief, stats))
        brief.since_last_date = datetime.fromisoformat(previous["generated_at"])
    return {"brief": brief, "models_used": models, "assumptions": notes}


def remember_node(state: ScoutState, config: RunnableConfig, *, store: BaseStore) -> dict[str, Any]:
    """Save this brief's snapshot and the user's country and currency for later runs."""
    brief = state.get("brief")
    if brief is None or store is None:
        return {}
    user = user_id(config)
    request = state["request"]
    if brief.run_notes.data_source == "live":
        save_snapshot(store, user, snapshot(brief, state.get("stats")))
    save_preferences(store, user, country=request.country, currency=request.currency)
    return {}


def render_node(state: ScoutState) -> dict[str, Any]:
    return {"brief_markdown": brief_to_markdown(state["brief"], state.get("stats"))}
