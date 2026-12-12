"""Errors raised by job sources. Tools turn these into notes, never crashes."""

from __future__ import annotations


class SourceError(Exception):
    """Base error for a job source."""

    def __init__(self, source: str, message: str) -> None:
        super().__init__(f"{source}: {message}")
        self.source = source
        self.message = message


class SourceAuthError(SourceError):
    """Key missing or rejected. Retrying will not help."""


class SourceNotFound(SourceError):
    """Resource does not exist, for example a wrong company board slug."""


class SourceRateLimited(SourceError):
    """Provider returned 429."""

    def __init__(self, source: str, message: str, retry_after: float | None = None) -> None:
        super().__init__(source, message)
        self.retry_after = retry_after


class SourceUnavailable(SourceError):
    """Timeout, connection problem, server error or malformed response."""


class BudgetExhausted(SourceError):
    """The credit budget for this run or this month is used up."""
