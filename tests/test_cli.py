import json

import pytest

from agent import cli
from agent.llm.pool import set_pool_factory
from agent.tools import set_clients_factory
from tests.fakes import FakePool, install_fake_clients
from tests.test_graph_intake import AMBIGUOUS, PLAN, RESOLVED


def test_cli_walks_through_both_pauses(monkeypatch, capsys, tmp_path):
    pool = FakePool({"IntakeAssessment": [AMBIGUOUS, RESOLVED], "SearchPlan": [PLAN]})
    set_pool_factory(lambda: pool)
    install_fake_clients()
    answers = iter(["software", "Austin", "e", "Backend Engineer", "14"])
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    try:
        code = cli.main(["Engineer, Texas", "--out", str(tmp_path)])
    finally:
        set_pool_factory(None)
        set_clients_factory(None)
    out = capsys.readouterr().out
    assert code == 0  # extraction and writing are not scripted: fallbacks still give a brief
    assert list(tmp_path.glob("*/brief.json")) and list(tmp_path.glob("*/brief.md"))
    assert "Which kind of engineer?" in prompts[0] and "Search plan:" in out
    assert "Search plan:" in out


def test_cli_preset_answers_auto_approve_and_save_to(monkeypatch, capsys, tmp_path):
    from tests.test_graph_analyse import extract_all, faithful_writer

    pool = FakePool(
        {
            "IntakeAssessment": [AMBIGUOUS, RESOLVED],
            "SearchPlan": [PLAN],
            "BatchExtraction": [extract_all],
            "BriefNarrative": [faithful_writer],
        }
    )
    set_pool_factory(lambda: pool)
    install_fake_clients()
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("should not prompt"))
    target = tmp_path / "sample"
    try:
        code = cli.main(
            [
                "Engineer, Texas",
                "--answers",
                "software; Austin",
                "--yes",
                "--save-to",
                str(target),
                "--max-postings",
                "30",
            ]
        )
    finally:
        set_pool_factory(None)
        set_clients_factory(None)
        from agent.config import get_settings

        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert code == 0 and "Approved automatically" in out and "> software" in out
    saved = json.loads((target / "questions.json").read_text())
    assert [qa["answer"] for qa in saved["questions_and_answers"]] == ["software", "Austin"]
    brief = json.loads((target / "brief.json").read_text())
    assert brief["run_notes"]["postings_analysed"] == 30


def test_cli_timeout_stops_cleanly(monkeypatch, capsys, tmp_path):
    pool = FakePool({"IntakeAssessment": [AMBIGUOUS]})
    set_pool_factory(lambda: pool)
    try:
        code = cli.main(["Engineer", "--timeout", "0.000001", "--out", str(tmp_path)])
    finally:
        set_pool_factory(None)
    assert code == 2 and "passed its" in capsys.readouterr().out
