"""Classify provider exceptions so the pool knows whether to retry, rotate or stop.

Providers raise different exception types (groq, google genai, httpx). Instead
of importing each one, we read status codes from the exception and its causes,
then fall back to message text.
"""

from __future__ import annotations

import asyncio
import re
import socket
from enum import Enum

import httpx


class ErrorKind(str, Enum):
    RATE_LIMIT = "rate_limit"  # 429 or quota: cool this model down, try the next
    AUTH = "auth"  # 401 or 403: key missing or wrong, disable provider
    MODEL_GONE = "model_gone"  # 404 or decommissioned: disable this model
    CONTEXT = "context"  # prompt too large: caller should split the batch
    TRANSIENT = "transient"  # 5xx, timeout, connection: short cool down, try next
    BAD_REQUEST = "bad_request"  # other 4xx: try the next model once
    UNKNOWN = "unknown"


class LLMError(Exception):
    """Raised when the pool cannot complete a call."""


class ContextTooLarge(LLMError):
    """The prompt does not fit. Split the input and try again."""


class AllModelsFailed(LLMError):
    """Every model in the pool failed or is cooling down."""

    def __init__(self, task: str, attempts: list[str]) -> None:
        detail = "; ".join(attempts) if attempts else "no usable models configured"
        super().__init__(f"{task}: all models failed ({detail})")
        self.attempts = attempts


_TEXT_RULES = (
    (
        ErrorKind.CONTEXT,
        r"context.?length|context window|too many tokens|request too large|"
        r"maximum context|reduce the length|token limit|\b413\b",
    ),
    (
        ErrorKind.RATE_LIMIT,
        r"\b429\b|rate.?limit|quota|resource.?exhausted|too many requests|"
        r"tokens per minute|requests per (?:minute|day)",
    ),
    (
        ErrorKind.AUTH,
        r"\b401\b|\b403\b|api.?key|unauthori[sz]ed|permission denied|"
        r"invalid authentication|forbidden",
    ),
    (
        ErrorKind.MODEL_GONE,
        r"decommission|model.{0,40}(?:not found|does not exist|not supported)|"
        r"\b404\b|no longer (?:available|supported)",
    ),
    (
        ErrorKind.TRANSIENT,
        r"timed? ?out|timeout|connection|temporarily|unavailable|overloaded|"
        r"\b50[0234]\b|internal server error|bad gateway",
    ),
)


def _status(exc: BaseException) -> int | None:
    for attr in ("status_code", "code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and 100 <= value < 600:
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def _chain(exc: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in seen and len(seen) < 6:
        seen.append(current)
        current = current.__cause__ or current.__context__
    return seen


def classify(exc: BaseException) -> ErrorKind:
    chain = _chain(exc)
    for item in chain:
        if isinstance(
            item,
            (
                TimeoutError,
                asyncio.TimeoutError,
                httpx.TimeoutException,
                httpx.ConnectError,
                socket.timeout,
                ConnectionError,
            ),
        ):
            return ErrorKind.TRANSIENT
        status = _status(item)
        if status == 429:
            return ErrorKind.RATE_LIMIT
        if status in (401, 403):
            return ErrorKind.AUTH
        if status == 413:
            return ErrorKind.CONTEXT
        if status == 404:
            return ErrorKind.MODEL_GONE
        if status is not None and status >= 500:
            return ErrorKind.TRANSIENT
    text = " ".join(f"{type(i).__name__}: {i}" for i in chain).lower()
    for kind, pattern in _TEXT_RULES:
        if re.search(pattern, text):
            return kind
    if any(_status(i) and 400 <= _status(i) < 500 for i in chain):
        return ErrorKind.BAD_REQUEST
    return ErrorKind.UNKNOWN


def retry_after_seconds(exc: BaseException) -> float | None:
    for item in _chain(exc):
        response = getattr(item, "response", None)
        headers = getattr(response, "headers", None)
        if headers is not None:
            value = headers.get("retry-after")
            try:
                if value is not None:
                    return float(value)
            except (TypeError, ValueError):
                pass
        match = re.search(r"(?:try again|retry) in ([\d.]+)\s*s", str(item), re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None
