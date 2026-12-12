from datetime import datetime, timezone

import pytest

from agent.sources.budget import CreditBudget
from agent.sources.errors import BudgetExhausted


def _budget(tmp_path, month=12, monthly=10, per_run=4):
    return CreditBudget(
        tmp_path / "usage.json",
        source="jsearch",
        monthly_limit=monthly,
        per_run_limit=per_run,
        clock=lambda: datetime(2026, month, 12, tzinfo=timezone.utc),
    )


def test_allowance_is_capped_by_run_limit(tmp_path):
    budget = _budget(tmp_path)
    assert budget.allowance("run1", 10) == 4
    budget.spend("run1", 4)
    with pytest.raises(BudgetExhausted, match="this run"):
        budget.allowance("run1", 1)
    assert budget.allowance("run2", 2) == 2


def test_allowance_is_capped_by_month_and_persists(tmp_path):
    budget = _budget(tmp_path)
    for run in ("a", "b"):
        budget.spend(run, 4)
    reloaded = _budget(tmp_path)
    assert reloaded.used_this_month() == 8
    assert reloaded.allowance("c", 4) == 2
    reloaded.spend("c", 2)
    with pytest.raises(BudgetExhausted, match="this month"):
        reloaded.allowance("d", 1)


def test_new_month_resets(tmp_path):
    _budget(tmp_path).spend("a", 4)
    assert _budget(tmp_path, month=11).used_this_month() == 0
