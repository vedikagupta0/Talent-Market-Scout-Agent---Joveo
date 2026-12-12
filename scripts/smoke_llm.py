"""Check every model in LLM_POOL with one small intake call each.

Usage: python scripts/smoke_llm.py "Engineer, Texas"
Shows which models answer, which are rate limited, and which names are wrong.
"""

from __future__ import annotations

import sys
import time

from agent.config import get_settings
from agent.llm.errors import LLMError
from agent.llm.pool import LLMPool, build_pool
from agent.llm.prompts import intake_messages
from agent.schemas import IntakeAssessment


def main() -> int:
    request = sys.argv[1] if len(sys.argv) > 1 else "Engineer, Texas"
    full = build_pool(get_settings())
    failures = 0
    for entry in full.entries:
        if entry.disabled:
            print(f"SKIP  {entry.label:40} {entry.disabled}")
            continue
        single = LLMPool([(entry.provider, entry.model)], full.factory, max_wait_seconds=0)
        started = time.monotonic()
        try:
            result, _ = single.structured(
                IntakeAssessment, intake_messages(request, [], final_round=False), task="smoke"
            )
        except LLMError as exc:
            failures += 1
            print(f"FAIL  {entry.label:40} {exc}")
            continue
        took = time.monotonic() - started
        print(
            f"ok    {entry.label:40} {took:4.1f}s  clear={result.is_clear}  "
            f"role={result.request.role!r}  questions={result.questions}"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
