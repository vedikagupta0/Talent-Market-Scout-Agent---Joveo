"""Search planning and the optional plan approval pause."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from agent.config import get_settings
from agent.llm.errors import LLMError
from agent.llm.prompts import plan_messages
from agent.nodes.common import clean_answer, pool
from agent.schemas import HiringRequest, SearchPlan
from agent.state import ScoutState

log = logging.getLogger(__name__)

MAX_TITLES = 4


def fallback_plan(request: HiringRequest) -> SearchPlan:
    settings = get_settings()
    return SearchPlan(
        title_variants=[request.role or "jobs"],
        location=request.location or request.country or settings.default_country,
        country=request.country or settings.default_country,
        max_days_old=settings.default_days,
        target_postings=settings.default_target_postings,
        rationale="Default plan: the planning model was unavailable.",
    )


def enforce_limits(plan: SearchPlan, request: HiringRequest) -> SearchPlan:
    """Keep the plan inside what the request and the budget allow."""
    settings = get_settings()
    titles = list(plan.title_variants)
    if request.role and request.role.lower() not in {t.lower() for t in titles}:
        titles.insert(0, request.role)
    return SearchPlan(
        title_variants=titles[:MAX_TITLES],
        location=request.location or plan.location,
        country=request.country or plan.country,
        max_days_old=min(plan.max_days_old, 30),
        distance_km=plan.distance_km,
        target_postings=max(30, min(plan.target_postings, settings.max_postings)),
        rationale=plan.rationale,
    )


def plan_node(state: ScoutState) -> dict[str, Any]:
    request: HiringRequest = state["request"]
    try:
        plan, model = pool().structured(SearchPlan, plan_messages(request), task="plan")
    except LLMError as exc:
        log.warning("planning failed, using default plan: %s", exc)
        return {
            "search_plan": fallback_plan(request),
            "errors": [f"Planning model unavailable, used a default plan ({exc})"],
            "assumptions": ["Searched the requested title only, last 7 days."],
        }
    return {"search_plan": enforce_limits(plan, request), "models_used": [model]}


def _apply_edits(plan: SearchPlan, edits: dict[str, Any], request: HiringRequest) -> SearchPlan:
    allowed = {"title_variants", "location", "max_days_old", "target_postings"}
    merged = {**plan.model_dump(), **{k: v for k, v in edits.items() if k in allowed}}
    if isinstance(merged.get("title_variants"), str):
        merged["title_variants"] = [t.strip() for t in merged["title_variants"].split(",")]
    edited = SearchPlan.model_validate(merged)
    if "location" in edits:
        request = request.model_copy(update={"location": edited.location})
    return enforce_limits(edited, request)


def approve_plan_node(state: ScoutState) -> dict[str, Any]:
    wants_pause = state.get("approve_plan")
    if wants_pause is None:
        wants_pause = get_settings().approve_plan
    if not wants_pause:
        return {"plan_approved": True}

    plan: SearchPlan = state["search_plan"]
    request: HiringRequest = state["request"]
    value = interrupt({"type": "approve_plan", "plan": plan.model_dump(mode="json")})

    action, edits = "approve", {}
    if isinstance(value, dict):
        action = str(value.get("action", "approve")).lower()
        edits = value.get("plan") or {}
    elif isinstance(value, str):
        action = clean_answer(value).lower() or "approve"

    if action in {"reject", "cancel", "no", "stop"}:
        return {"plan_approved": False, "fatal_error": "Run cancelled at plan approval."}
    if action == "edit" and edits:
        try:
            edited = _apply_edits(plan, edits, request)
        except ValidationError as exc:
            note = f"Plan edit ignored, invalid values: {exc.errors()[0].get('msg')}"
            return {"plan_approved": True, "assumptions": [note]}
        return {
            "search_plan": edited,
            "plan_approved": True,
            "assumptions": ["Search plan edited by the user before fetching."],
        }
    return {"plan_approved": True}


def route_after_approval(state: ScoutState) -> str:
    return "end" if state.get("fatal_error") else "fetch"
