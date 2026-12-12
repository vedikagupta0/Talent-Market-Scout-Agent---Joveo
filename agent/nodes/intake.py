"""Intake and clarification: the first routing decision and the first pause."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from agent.config import get_settings
from agent.llm.errors import LLMError
from agent.llm.prompts import intake_messages
from agent.memory import load_preferences, user_id
from agent.nodes.common import clean_answer, pool
from agent.schemas import QA, IntakeAssessment
from agent.sources.geo import currency_for
from agent.state import ScoutState

log = logging.getLogger(__name__)

FALLBACK_QUESTION = "Which role are you hiring for, and in which city or country?"
MAX_REQUEST_CHARS = 1000


def _finalise(
    assessment: IntakeAssessment, *, final_round: bool, preferences: dict | None = None
) -> tuple[IntakeAssessment, list[str]]:
    """Python checks on the LLM verdict, so routing never rests on the model alone."""
    request = assessment.request
    notes: list[str] = []
    settings = get_settings()

    remembered = (preferences or {}).get("country")
    if request.location and not request.country:
        request.country = remembered or settings.default_country
        source = "your usual country from earlier runs" if remembered else "the default"
        notes.append(f"Country not stated; used '{request.country}', {source}.")
    saved_currency = (preferences or {}).get("currency")
    if not request.currency and saved_currency and remembered and request.country == remembered:
        request.currency = saved_currency
        notes.append(f"Pay reported in {saved_currency}, your saved currency.")
    if request.country and not request.currency:
        request.currency = currency_for(request.country)
        if request.currency:
            notes.append(f"Pay reported in {request.currency}, the local currency.")

    questions = [q.strip() for q in assessment.questions if q and q.strip()][:3]
    is_clear = assessment.is_clear and bool(request.role and request.location)
    if final_round:
        is_clear = bool(request.role and request.location)
        questions = []
    elif not is_clear and not questions:
        questions = [FALLBACK_QUESTION]

    return (
        IntakeAssessment(
            request=request,
            is_clear=is_clear,
            questions=[] if is_clear else questions,
            assumptions=assessment.assumptions,
        ),
        notes,
    )


def intake_node(state: ScoutState, config: RunnableConfig, *, store: BaseStore) -> dict[str, Any]:
    settings = get_settings()
    prefs = load_preferences(store, user_id(config))
    raw = (state.get("raw_request") or "")[:MAX_REQUEST_CHARS]
    rounds = state.get("clarify_rounds", 0)
    final_round = rounds >= settings.max_clarify_rounds
    try:
        assessment, model = pool().structured(
            IntakeAssessment,
            intake_messages(
                raw, state.get("clarifications", []), final_round=final_round, preferences=prefs
            ),
            task="intake",
        )
    except LLMError as exc:
        log.error("intake failed: %s", exc)
        return {"fatal_error": f"Could not read the request: {exc}", "errors": [str(exc)]}

    checked, notes = _finalise(assessment, final_round=final_round, preferences=prefs)
    update: dict[str, Any] = {
        "request": checked.request,
        "is_clear": checked.is_clear,
        "pending_questions": checked.questions,
        "assumptions": [*checked.assumptions, *notes],
        "models_used": [model],
    }
    if final_round and not checked.is_clear:
        update["fatal_error"] = (
            "The request still has no clear role and location after clarification. "
            "Please start again with both, for example 'Data Analyst, Bangalore'."
        )
    return update


def _answers_from_resume(value: Any, questions: list[str], round_no: int) -> list[QA]:
    """Accept a dict keyed by question, a list in question order, or one string."""
    if isinstance(value, dict):
        answers = [value.get(q, value.get(str(i), "")) for i, q in enumerate(questions)]
    elif isinstance(value, (list, tuple)):
        answers = list(value) + [""] * (len(questions) - len(value))
    else:
        answers = [value] + [""] * (len(questions) - 1)
    return [
        QA(question=q, answer=clean_answer(a) or "(no answer)", round=round_no)
        for q, a in zip(questions, answers, strict=False)  # extra answers are ignored
    ]


def clarify_node(state: ScoutState) -> dict[str, Any]:
    questions = state.get("pending_questions") or [FALLBACK_QUESTION]
    round_no = state.get("clarify_rounds", 0) + 1
    # The run stops here until the caller resumes with Command(resume=answers).
    value = interrupt({"type": "clarify", "round": round_no, "questions": questions})
    return {
        "clarifications": _answers_from_resume(value, questions, round_no),
        "clarify_rounds": round_no,
        "pending_questions": [],
    }


def route_after_intake(state: ScoutState) -> str:
    if state.get("fatal_error"):
        return "end"
    if state.get("is_clear"):
        return "plan"
    return "clarify"
