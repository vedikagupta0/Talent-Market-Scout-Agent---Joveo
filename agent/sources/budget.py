"""Credit budget for paid or capped APIs, persisted across runs.

Two limits apply at once: credits left this calendar month (UTC) and credits
left for the current run. A call is only made when both allow it.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from agent.sources.errors import BudgetExhausted

_MAX_RUNS_KEPT = 50


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CreditBudget:
    def __init__(
        self,
        path: Path,
        *,
        source: str,
        monthly_limit: int,
        per_run_limit: int,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self.path = Path(path)
        self.source = source
        self.monthly_limit = monthly_limit
        self.per_run_limit = per_run_limit
        self._clock = clock
        self._lock = threading.Lock()

    def _month(self) -> str:
        return self._clock().strftime("%Y-%m")

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        data.setdefault("months", {})
        data.setdefault("runs", {})
        return data

    def _save(self, data: dict) -> None:
        runs = data["runs"]
        if len(runs) > _MAX_RUNS_KEPT:
            for old in list(runs)[: len(runs) - _MAX_RUNS_KEPT]:
                runs.pop(old)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def used_this_month(self) -> int:
        return self._load()["months"].get(self._month(), 0)

    def used_by_run(self, run_id: str) -> int:
        return self._load()["runs"].get(run_id, 0)

    def allowance(self, run_id: str, wanted: int) -> int:
        """Credits that may be spent now, at most `wanted`. Raises when zero."""
        data = self._load()
        month_left = self.monthly_limit - data["months"].get(self._month(), 0)
        run_left = self.per_run_limit - data["runs"].get(run_id, 0)
        granted = max(0, min(wanted, month_left, run_left))
        if granted == 0:
            scope = "this month" if month_left <= 0 else "this run"
            raise BudgetExhausted(self.source, f"credit budget used up for {scope}")
        return granted

    def spend(self, run_id: str, credits: int) -> None:
        if credits <= 0:
            return
        with self._lock:
            data = self._load()
            month = self._month()
            data["months"][month] = data["months"].get(month, 0) + credits
            data["runs"][run_id] = data["runs"].get(run_id, 0) + credits
            self._save(data)
