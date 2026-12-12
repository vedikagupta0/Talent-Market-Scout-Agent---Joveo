"""Helpers shared by nodes."""

from __future__ import annotations

from agent.llm.pool import LLMPool, get_pool


def pool() -> LLMPool:
    return get_pool()


def clean_answer(value: object) -> str:
    text = "" if value is None else str(value)
    return " ".join(text.split())[:500]
