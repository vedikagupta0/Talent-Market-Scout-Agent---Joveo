"""HTTP helper with retries that classifies failures for the agent.

Retry policy
429             wait (Retry-After header when given) and retry
5xx, timeouts   back off exponentially and retry
401, 403        stop at once: the key is wrong, retrying wastes quota
404             stop at once: the resource does not exist
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from agent.sources.errors import (
    SourceAuthError,
    SourceError,
    SourceNotFound,
    SourceRateLimited,
    SourceUnavailable,
)

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
USER_AGENT = "talent-market-scout/0.1 (assessment project)"


def build_client(timeout: httpx.Timeout = DEFAULT_TIMEOUT) -> httpx.Client:
    return httpx.Client(timeout=timeout, headers={"User-Agent": USER_AGENT})


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _classify(source: str, response: httpx.Response) -> SourceError | None:
    code = response.status_code
    if code < 400:
        return None
    if code in (401, 403):
        return SourceAuthError(source, f"access refused (HTTP {code}), check the API key")
    if code == 404:
        return SourceNotFound(source, f"not found: {response.request.url.path}")
    if code == 429:
        return SourceRateLimited(source, "rate limited (HTTP 429)", _retry_after(response))
    if code >= 500:
        return SourceUnavailable(source, f"server error (HTTP {code})")
    return SourceError(source, f"request rejected (HTTP {code})")


def get_json(
    client: httpx.Client,
    url: str,
    *,
    source: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_attempts: int = 3,
    backoff_base: float = 1.5,
    max_wait: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """GET a URL and return parsed JSON, retrying only failures worth retrying."""
    last_error: SourceError | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.get(url, params=params, headers=headers)
        except httpx.TimeoutException:
            last_error = SourceUnavailable(source, "request timed out")
        except httpx.HTTPError as exc:
            last_error = SourceUnavailable(source, f"connection failed ({type(exc).__name__})")
        else:
            error = _classify(source, response)
            if error is None:
                try:
                    return response.json()
                except (json.JSONDecodeError, ValueError):
                    last_error = SourceUnavailable(source, "response was not valid JSON")
            elif not isinstance(error, (SourceRateLimited, SourceUnavailable)):
                # Auth, not found and other client errors will not improve on retry.
                raise error
            else:
                last_error = error

        if attempt == max_attempts:
            break
        wait = backoff_base * (2 ** (attempt - 1))
        if isinstance(last_error, SourceRateLimited) and last_error.retry_after:
            wait = last_error.retry_after
        wait = min(wait, max_wait)
        log.warning("%s; retry %d of %d in %.1fs", last_error, attempt, max_attempts - 1, wait)
        sleep(wait)

    assert last_error is not None
    raise last_error
