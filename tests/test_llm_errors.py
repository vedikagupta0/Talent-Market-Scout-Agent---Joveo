import httpx
import pytest

from agent.llm.errors import ErrorKind, classify, retry_after_seconds


def _groq(cls_name, status, message="boom", headers=None):
    import groq

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, request=request, headers=headers or {})
    return getattr(groq, cls_name)(message, response=response, body=None)


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (_groq("RateLimitError", 429), ErrorKind.RATE_LIMIT),
        (_groq("AuthenticationError", 401), ErrorKind.AUTH),
        (_groq("PermissionDeniedError", 403), ErrorKind.AUTH),
        (_groq("NotFoundError", 404), ErrorKind.MODEL_GONE),
        (_groq("InternalServerError", 503), ErrorKind.TRANSIENT),
        (
            _groq("BadRequestError", 400, "The model `x` has been decommissioned"),
            ErrorKind.MODEL_GONE,
        ),
        (
            _groq("BadRequestError", 400, "Please reduce the length of the messages"),
            ErrorKind.CONTEXT,
        ),
        (_groq("BadRequestError", 400, "tool call validation failed"), ErrorKind.BAD_REQUEST),
        (TimeoutError("read timed out"), ErrorKind.TRANSIENT),
        (httpx.ConnectError("refused"), ErrorKind.TRANSIENT),
        (RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded"), ErrorKind.RATE_LIMIT),
        (RuntimeError("API key not valid. Please pass a valid API key."), ErrorKind.AUTH),
        (RuntimeError("something odd"), ErrorKind.UNKNOWN),
    ],
)
def test_classify(exc, kind):
    assert classify(exc) is kind


def test_classify_follows_cause_chain():
    try:
        try:
            raise _groq("RateLimitError", 429)
        except Exception as inner:
            raise ValueError("wrapped") from inner
    except ValueError as outer:
        assert classify(outer) is ErrorKind.RATE_LIMIT


def test_retry_after_from_header_and_text():
    assert retry_after_seconds(_groq("RateLimitError", 429, headers={"retry-after": "7"})) == 7
    assert retry_after_seconds(RuntimeError("Please try again in 12.5s.")) == 12.5
    assert retry_after_seconds(RuntimeError("nope")) is None
