"""Rotating pool of chat models.

Free tiers limit each model separately, so when one model is rate limited the
call moves to the next model instead of waiting. Failures are classified:

rate limit        cool this model down (Retry-After when given), try the next
timeout, 5xx      short cool down, try the next
bad key           disable every model of that provider for the session
model retired     disable that model for the session
malformed output  ask the same model once more with the error, then move on
prompt too large  stop and raise ContextTooLarge so the caller can split input

If every model is cooling down, the pool waits for the earliest one, within a
time limit, before giving up with AllModelsFailed.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from agent.config import Settings, get_settings
from agent.llm.errors import (
    AllModelsFailed,
    ContextTooLarge,
    ErrorKind,
    LLMError,
    classify,
    retry_after_seconds,
)
from agent.sources.cache import DiskCache

log = logging.getLogger(__name__)

T = TypeVar("T")
S = TypeVar("S", bound=BaseModel)
ModelFactory = Callable[[str, str], BaseChatModel]

RATE_LIMIT_COOLDOWN = 60.0
TRANSIENT_COOLDOWN = 15.0
BAD_REQUEST_COOLDOWN = 30.0
MAX_ATTEMPTS_PER_MODEL = 2


class MalformedOutput(LLMError):
    """The model replied, but not in the required structure."""


@dataclass
class PoolEntry:
    provider: str
    model: str
    cooldown_until: float = 0.0
    disabled: str | None = None
    tpm: int | None = None
    rpm: int | None = None
    usage: deque[tuple[float, int]] = field(default_factory=deque, repr=False)
    _client: BaseChatModel | None = field(default=None, repr=False)

    def free_at(self, now: float, tokens: int) -> float:
        """Earliest time this model can take a call of `tokens` within its minute limits."""
        while self.usage and now - self.usage[0][0] >= 60:
            self.usage.popleft()
        if self.tpm is not None and tokens > self.tpm:
            return float("inf")  # never fits this model
        ready = now
        if self.rpm is not None and len(self.usage) >= self.rpm:
            ready = max(ready, self.usage[len(self.usage) - self.rpm][0] + 60)
        if self.tpm is not None:
            used = sum(t for _, t in self.usage)
            for stamp, spent in self.usage:
                if used + tokens <= self.tpm:
                    break
                used -= spent
                ready = max(ready, stamp + 60)
        return max(ready, self.cooldown_until)

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_pool(items: Sequence[str]) -> list[tuple[str, str]]:
    parsed = []
    for item in items:
        provider, sep, model = item.strip().partition(":")
        if not sep or not provider or not model:
            log.warning("ignoring malformed LLM_POOL entry %r (expected provider:model)", item)
            continue
        parsed.append((provider.strip(), model.strip()))
    return parsed


_KEY_FIELDS = {"groq": "groq_api_key", "google_genai": "google_api_key"}
# Gemini 3 models ignore temperature and warn when it is sent.
_FIXED_SAMPLING = {"google_genai"}
_TOOL_CALL_FAILED = re.compile(
    r"failed to call a function|tool_use_failed|failed_generation", re.IGNORECASE
)


def _invoke_structured(
    model: BaseChatModel, schema: type[BaseModel], convo: list[BaseMessage]
) -> Any:
    """Structured output through tool calling, falling back to JSON mode.

    Some models cannot reliably produce the tool call that tool calling based
    structured output needs. For those, ask for plain JSON with the schema in
    the prompt; the reply is still validated against the same schema.
    """
    try:
        return model.with_structured_output(schema, include_raw=True).invoke(convo)
    except Exception as exc:  # noqa: BLE001  re raised unless it is a tool call failure
        if not _TOOL_CALL_FAILED.search(str(exc)):
            raise
        log.info("tool call structured output failed, retrying in JSON mode")
    guide = SystemMessage(
        "Reply with one JSON object only, no prose and no code fences, matching this "
        f"JSON schema:\n{json.dumps(schema.model_json_schema())}"
    )
    runnable = model.with_structured_output(schema, method="json_mode", include_raw=True)
    return runnable.invoke([guide, *convo])


def provider_key(settings: Settings, provider: str) -> str | None:
    field_name = _KEY_FIELDS.get(provider)
    secret = getattr(settings, field_name, None) if field_name else None
    value = secret.get_secret_value().strip() if secret else ""
    return value or None


def default_factory(settings: Settings) -> ModelFactory:
    def make(provider: str, model: str) -> BaseChatModel:
        from langchain.chat_models import init_chat_model

        kwargs: dict[str, Any] = {
            "model_provider": provider,
            "max_retries": 0,  # the pool does retries and rotation itself
            "timeout": settings.llm_timeout_seconds,
        }
        if provider not in _FIXED_SAMPLING:
            kwargs["temperature"] = 0
        key = provider_key(settings, provider)
        if key:
            kwargs["api_key"] = key
        return init_chat_model(model, **kwargs)

    return make


OUTPUT_ALLOWANCE = 1200


def estimate_call_tokens(messages: Sequence[BaseMessage]) -> int:
    """Rough tokens for a call: input text plus room for the reply."""
    return sum(len(str(m.content)) for m in messages) // 4 + OUTPUT_ALLOWANCE


def _messages_key(task: str, schema: type[BaseModel], messages: Sequence[BaseMessage]) -> str:
    return DiskCache.make_key(task, schema.__name__, [(m.type, str(m.content)) for m in messages])


class LLMPool:
    def __init__(
        self,
        models: Sequence[tuple[str, str]],
        factory: ModelFactory,
        *,
        missing_keys: set[str] | None = None,
        tokens_per_minute: dict[str, int] | None = None,
        requests_per_minute: dict[str, int] | None = None,
        cache: DiskCache | None = None,
        max_wait_seconds: float = 45.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.entries = [PoolEntry(p, m) for p, m in models]
        for entry in self.entries:
            if entry.provider in (missing_keys or set()):
                entry.disabled = "no API key configured"
            entry.tpm = (tokens_per_minute or {}).get(entry.provider)
            entry.rpm = (requests_per_minute or {}).get(entry.provider)
        self.factory = factory
        self.cache = cache
        self.max_wait_seconds = max_wait_seconds
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    # pool state

    def status(self) -> list[dict[str, Any]]:
        now = self._clock()
        return [
            {
                "model": e.label,
                "disabled": e.disabled,
                "cooling_for": max(0.0, round(e.cooldown_until - now, 1)),
            }
            for e in self.entries
        ]

    def _client(self, entry: PoolEntry) -> BaseChatModel:
        if entry._client is None:
            entry._client = self.factory(entry.provider, entry.model)
        return entry._client

    def _penalise(self, entry: PoolEntry, exc: BaseException) -> ErrorKind:
        kind = ErrorKind.BAD_REQUEST if isinstance(exc, MalformedOutput) else classify(exc)
        now = self._clock()
        with self._lock:
            if kind is ErrorKind.RATE_LIMIT:
                wait = retry_after_seconds(exc) or RATE_LIMIT_COOLDOWN
                entry.cooldown_until = now + min(wait, 300.0)
            elif kind is ErrorKind.AUTH:
                for other in self.entries:
                    if other.provider == entry.provider:
                        other.disabled = "API key rejected"
            elif kind is ErrorKind.MODEL_GONE:
                entry.disabled = "model not available"
            elif kind is ErrorKind.BAD_REQUEST:
                entry.cooldown_until = now + (
                    0 if isinstance(exc, MalformedOutput) else BAD_REQUEST_COOLDOWN
                )
            elif kind is not ErrorKind.CONTEXT:
                entry.cooldown_until = now + TRANSIENT_COOLDOWN
        return kind

    def _claim(self, fresh: list[PoolEntry], tokens: int) -> tuple[PoolEntry | None, float]:
        """Reserve the first model with room for this call, or say how long to wait."""
        with self._lock:
            now = self._clock()
            soonest = float("inf")
            for entry in fresh:
                if entry.disabled is not None:
                    continue
                free = entry.free_at(now, tokens)
                if free <= now:
                    entry.usage.append((now, tokens))
                    return entry, 0.0
                soonest = min(soonest, free)
            return None, soonest - now

    def _run(
        self, task: str, call: Callable[[BaseChatModel], T], tokens: int = OUTPUT_ALLOWANCE
    ) -> tuple[T, str]:
        attempts: list[str] = []
        tries: dict[str, int] = {}
        started = self._clock()
        while True:
            now = self._clock()
            live = [e for e in self.entries if e.disabled is None]
            fresh = [e for e in live if tries.get(e.label, 0) < MAX_ATTEMPTS_PER_MODEL]
            if not fresh:
                skipped = [f"{e.label}: {e.disabled}" for e in self.entries if e.disabled]
                raise AllModelsFailed(task, attempts + skipped)
            entry, wait = self._claim(fresh, tokens)
            if entry is None:
                if wait == float("inf"):
                    raise ContextTooLarge(
                        f"{task}: about {tokens} tokens exceeds every model limit"
                    )
                if (now - started) + wait > self.max_wait_seconds:
                    raise AllModelsFailed(task, attempts + [f"all models busy for {wait:.0f}s"])
                log.info("%s: all models at their limits, waiting %.1fs", task, wait)
                self._sleep(max(wait, 0.05))
                continue
            tries[entry.label] = tries.get(entry.label, 0) + 1
            try:
                result = call(self._client(entry))
            except ContextTooLarge:
                raise
            except Exception as exc:  # noqa: BLE001  every provider error is classified
                kind = self._penalise(entry, exc)
                if kind is ErrorKind.CONTEXT:
                    raise ContextTooLarge(f"{task}: prompt too large for {entry.label}") from exc
                note = f"{entry.label}: {kind.value} ({str(exc).splitlines()[0][:120]})"
                attempts.append(note)
                # Rotation is normal on free tiers; only a total failure is a warning.
                log.info("%s moved on from %s", task, note)
                continue
            if attempts:
                log.info("%s succeeded on %s after %d failures", task, entry.label, len(attempts))
            return result, entry.label

    # public calls

    def structured(
        self,
        schema: type[S],
        messages: Sequence[BaseMessage],
        *,
        task: str,
        use_cache: bool = True,
    ) -> tuple[S, str]:
        """Call a model and return a validated instance of schema plus the model used."""
        key = _messages_key(task, schema, messages)
        if use_cache and self.cache is not None:
            hit = self.cache.get("llm", key)
            if hit is not None:
                try:
                    return schema.model_validate(hit["value"]), f"{hit['model']} (cached)"
                except (ValidationError, KeyError, TypeError):
                    pass

        def call(model: BaseChatModel) -> S:
            convo = list(messages)
            problem = "empty reply"
            for _ in range(2):
                out = _invoke_structured(model, schema, convo)
                parsed = out.get("parsed") if isinstance(out, dict) else out
                error = out.get("parsing_error") if isinstance(out, dict) else None
                if parsed is not None and error is None:
                    try:
                        return (
                            parsed if isinstance(parsed, schema) else schema.model_validate(parsed)
                        )
                    except ValidationError as exc:
                        problem = str(exc)[:600]
                else:
                    problem = str(error)[:600] if error else "empty reply"
                convo = [
                    *messages,
                    HumanMessage(
                        f"Your previous reply could not be used: {problem}\n"
                        f"Reply again with only the {schema.__name__} structure, every "
                        "required field present."
                    ),
                ]
            raise MalformedOutput(f"{schema.__name__} not returned: {problem}")

        value, label = self._run(task, call, estimate_call_tokens(messages))
        if use_cache and self.cache is not None:
            self.cache.set("llm", key, {"model": label, "value": value.model_dump(mode="json")})
        return value, label

    def with_tools(
        self, tools: Sequence[Any], messages: Sequence[BaseMessage], *, task: str
    ) -> tuple[AIMessage, str]:
        """Call a model with tools bound. Returns the assistant message and model used."""

        def call(model: BaseChatModel) -> AIMessage:
            reply = model.bind_tools(list(tools)).invoke(list(messages))
            if not isinstance(reply, AIMessage):
                raise MalformedOutput("reply was not an assistant message")
            if reply.invalid_tool_calls and not reply.tool_calls:
                bad = reply.invalid_tool_calls[0]
                raise MalformedOutput(f"invalid tool call {bad.get('name')}: {bad.get('error')}")
            return reply

        return self._run(task, call, estimate_call_tokens(messages))


def build_pool(settings: Settings, factory: ModelFactory | None = None) -> LLMPool:
    models = parse_pool(settings.llm_pool)
    providers = {p for p, _ in models}
    missing = {p for p in providers if p in _KEY_FIELDS and not provider_key(settings, p)}
    cache = (
        DiskCache(settings.cache_dir / "llm", ttl_seconds=7 * 86400) if settings.llm_cache else None
    )
    return LLMPool(
        models,
        factory or default_factory(settings),
        missing_keys=missing,
        tokens_per_minute=settings.provider_limits(settings.llm_tokens_per_minute),
        requests_per_minute=settings.provider_limits(settings.llm_requests_per_minute),
        cache=cache,
        max_wait_seconds=settings.llm_max_wait_seconds,
    )


_pool_factory: Callable[[], LLMPool] | None = None


def set_pool_factory(factory: Callable[[], LLMPool] | None) -> None:
    """Swap the pool, for tests."""
    global _pool_factory
    _pool_factory = factory
    _default_pool.cache_clear()


@lru_cache(maxsize=1)
def _default_pool() -> LLMPool:
    return build_pool(get_settings())


def get_pool() -> LLMPool:
    return _pool_factory() if _pool_factory else _default_pool()
