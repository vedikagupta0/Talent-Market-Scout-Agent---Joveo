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
