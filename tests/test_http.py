import httpx
import pytest

from agent.sources.errors import SourceAuthError, SourceNotFound, SourceUnavailable
from agent.sources.http import get_json
from tests.conftest import mock_client


def _sequence(*responses):
    calls = iter(responses)
    seen = []

    def handler(request):
        seen.append(request)
        return next(calls)

    return handler, seen


def test_retries_rate_limit_then_succeeds_using_retry_after():
    handler, seen = _sequence(
        httpx.Response(429, headers={"retry-after": "2"}), httpx.Response(200, json={"ok": 1})
    )
    waits = []
    data = get_json(mock_client(handler), "https://x/y", source="t", sleep=waits.append)
    assert data == {"ok": 1}
    assert len(seen) == 2 and waits == [2.0]


def test_auth_error_is_not_retried():
    handler, seen = _sequence(httpx.Response(401), httpx.Response(200, json={}))
    with pytest.raises(SourceAuthError):
        get_json(mock_client(handler), "https://x/y", source="t", sleep=lambda s: None)
    assert len(seen) == 1


def test_not_found_is_not_retried():
    handler, seen = _sequence(httpx.Response(404), httpx.Response(200, json={}))
    with pytest.raises(SourceNotFound):
        get_json(mock_client(handler), "https://x/y", source="t", sleep=lambda s: None)
    assert len(seen) == 1


def test_server_errors_exhaust_attempts():
    handler, seen = _sequence(*[httpx.Response(503)] * 3)
    with pytest.raises(SourceUnavailable):
        get_json(mock_client(handler), "https://x/y", source="t", sleep=lambda s: None)
    assert len(seen) == 3


def test_timeout_is_retried():
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json=[1])

    assert get_json(mock_client(handler), "https://x/y", source="t", sleep=lambda s: None) == [1]


def test_invalid_json_is_unavailable():
    handler, _ = _sequence(*[httpx.Response(200, content=b"<html>")] * 3)
    with pytest.raises(SourceUnavailable):
        get_json(mock_client(handler), "https://x/y", source="t", sleep=lambda s: None)
