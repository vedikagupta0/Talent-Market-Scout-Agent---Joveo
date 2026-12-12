import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from agent.llm.errors import AllModelsFailed, ContextTooLarge
from agent.llm.pool import LLMPool, parse_pool
from agent.sources.cache import DiskCache
from tests.test_llm_errors import _groq


class Answer(BaseModel):
    text: str


class FakeModel:
    """Plays a script of replies: exceptions are raised, dicts are returned."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.methods = []

    def _next(self):
        self.calls += 1
        item = self.script.pop(0) if self.script else {"parsed": None, "parsing_error": "empty"}
        if isinstance(item, BaseException):
            raise item
        return item

    def with_structured_output(self, schema, include_raw=False, method="function_calling"):
        self.methods.append(method)
        return self

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self._next()


class Clock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def _pool(scripts, *, missing=None, cache=None, max_wait=45):
    models = {f"m{i}": FakeModel(s) for i, s in enumerate(scripts)}
    clock = Clock()
    pool = LLMPool(
        [("groq" if i < 2 else "google_genai", f"m{i}") for i in range(len(scripts))],
        lambda provider, name: models[name],
        missing_keys=missing,
        cache=cache,
        max_wait_seconds=max_wait,
        clock=clock,
        sleep=clock.sleep,
    )
    return pool, models, clock


OK = {"parsed": Answer(text="hi"), "parsing_error": None}
MSGS = [HumanMessage("hello")]


def test_parse_pool_skips_bad_entries():
    assert parse_pool(["groq:openai/gpt-oss-120b", "nocolon", " google_genai : g "]) == [
        ("groq", "openai/gpt-oss-120b"),
        ("google_genai", "g"),
    ]


def test_rate_limit_rotates_and_cools_down():
    pool, models, clock = _pool(
        [[_groq("RateLimitError", 429, headers={"retry-after": "20"})], [OK]]
    )
    value, label = pool.structured(Answer, MSGS, task="t")
    assert value.text == "hi" and label == "groq:m1"
    assert pool.status()[0]["cooling_for"] == 20


def test_bad_key_disables_whole_provider():
    pool, models, _ = _pool([[_groq("AuthenticationError", 401)], [OK], [OK]])
    _, label = pool.structured(Answer, MSGS, task="t")
    assert label == "google_genai:m2"
    assert models["m1"].calls == 0
    assert pool.status()[1]["disabled"] == "API key rejected"


def test_retired_model_is_disabled():
    pool, _, _ = _pool([[_groq("NotFoundError", 404)], [OK]])
    pool.structured(Answer, MSGS, task="t")
    assert pool.status()[0]["disabled"] == "model not available"


def test_malformed_output_gets_one_correction_on_same_model():
    pool, models, _ = _pool([[{"parsed": None, "parsing_error": "missing text"}, OK]])
    value, label = pool.structured(Answer, MSGS, task="t")
    assert value.text == "hi" and label == "groq:m0" and models["m0"].calls == 2


def test_dict_output_is_validated_and_bad_dict_rotates():
    pool, _, _ = _pool(
        [
            [
                {"parsed": {"wrong": 1}, "parsing_error": None},
                {"parsed": {"wrong": 2}, "parsing_error": None},
            ],
            [{"parsed": {"text": "ok"}, "parsing_error": None}],
        ]
    )
    value, label = pool.structured(Answer, MSGS, task="t")
    assert value.text == "ok" and label == "groq:m1"


def test_waits_when_every_model_is_cooling_down():
    limited = _groq("RateLimitError", 429, headers={"retry-after": "10"})
    pool, _, clock = _pool([[limited, OK]])
    value, _ = pool.structured(Answer, MSGS, task="t")
    assert value.text == "hi" and clock.slept == [10]


def test_gives_up_when_wait_is_too_long():
    limited = _groq("RateLimitError", 429, headers={"retry-after": "120"})
    pool, _, _ = _pool([[limited, OK]], max_wait=30)
    with pytest.raises(AllModelsFailed, match="busy for"):
        pool.structured(Answer, MSGS, task="t")


def test_context_too_large_is_raised_for_the_caller():
    pool, models, _ = _pool([[_groq("BadRequestError", 400, "Request too large")], [OK]])
    with pytest.raises(ContextTooLarge):
        pool.structured(Answer, MSGS, task="t")
    assert models["m1"].calls == 0


def test_missing_keys_are_reported():
    pool, _, _ = _pool([[OK]], missing={"groq"})
    with pytest.raises(AllModelsFailed, match="no API key configured"):
        pool.structured(Answer, MSGS, task="t")


def test_every_model_fails_with_a_readable_summary():
    boom = RuntimeError("upstream exploded")
    pool, _, _ = _pool([[boom, boom], [boom, boom]], max_wait=100)
    with pytest.raises(AllModelsFailed) as info:
        pool.structured(Answer, MSGS, task="extract")
    assert "groq:m0: unknown (upstream exploded)" in str(info.value)


def test_cache_returns_previous_answer_without_calling(tmp_path):
    cache = DiskCache(tmp_path)
    pool, models, _ = _pool([[OK]], cache=cache)
    pool.structured(Answer, MSGS, task="t")
    value, label = pool.structured(Answer, MSGS, task="t")
    assert value.text == "hi" and label.endswith("(cached)") and models["m0"].calls == 1


def test_tools_call_rejects_invalid_tool_calls():
    bad = AIMessage(
        content="",
        invalid_tool_calls=[{"name": "search", "args": "{", "id": "1", "error": "bad json"}],
    )
    good = AIMessage(content="", tool_calls=[{"name": "search", "args": {}, "id": "2"}])
    pool, _, _ = _pool([[bad, bad], [good]])
    reply, label = pool.with_tools([], MSGS, task="fetch")
    assert reply.tool_calls[0]["id"] == "2" and label == "groq:m1"


def test_failed_tool_call_falls_back_to_json_mode_on_same_model():
    failed = _groq("BadRequestError", 400, "Failed to call a function. See failed_generation")
    pool, models, _ = _pool([[failed, OK]])
    value, label = pool.structured(Answer, MSGS, task="t")
    assert value.text == "hi" and label == "groq:m0"
    assert models["m0"].methods == ["function_calling", "json_mode"]


def _paced(scripts, tpm, rpm=None):
    models = {f"m{i}": FakeModel(s) for i, s in enumerate(scripts)}
    clock = Clock()
    pool = LLMPool(
        [("groq", f"m{i}") for i in range(len(scripts))],
        lambda provider, name: models[name],
        tokens_per_minute={"groq": tpm},
        requests_per_minute={"groq": rpm} if rpm else None,
        max_wait_seconds=120,
        clock=clock,
        sleep=clock.sleep,
    )
    return pool, models, clock


BIG = [HumanMessage("x" * 12_000)]  # about 3000 tokens plus the reply allowance


def test_pacing_moves_to_a_model_with_room_instead_of_hitting_429():
    pool, models, clock = _paced([[OK, OK], [OK]], tpm=7500)
    labels = [pool.structured(Answer, BIG, task="t", use_cache=False)[1] for _ in range(2)]
    assert labels == ["groq:m0", "groq:m1"]  # m0 has no room for a second big call
    assert clock.slept == []
    # Both full now: the third call waits for the minute window instead of risking a 429.
    assert pool.structured(Answer, BIG, task="t", use_cache=False)[1] == "groq:m0"
    assert abs(sum(clock.slept) - 60) < 1


def test_pacing_waits_for_the_minute_window_when_all_models_are_full():
    pool, models, clock = _paced([[OK, OK, OK]], tpm=5000)
    pool.structured(Answer, BIG, task="t", use_cache=False)
    pool.structured(Answer, BIG, task="t", use_cache=False)
    assert clock.slept and abs(sum(clock.slept) - 60) < 1


def test_requests_per_minute_are_respected():
    pool, models, clock = _paced([[OK] * 5], tpm=10**6, rpm=2)
    for _ in range(3):
        pool.structured(Answer, MSGS, task="t", use_cache=False)
    assert abs(sum(clock.slept) - 60) < 1


def test_call_bigger_than_any_model_limit_asks_caller_to_split():
    pool, models, _ = _paced([[OK]], tpm=2000)
    with pytest.raises(ContextTooLarge):
        pool.structured(Answer, BIG, task="t", use_cache=False)
    assert models["m0"].calls == 0
