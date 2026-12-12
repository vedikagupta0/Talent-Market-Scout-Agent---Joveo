"""Drive the Streamlit app end to end with fake models and job sources."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agent.llm.pool import set_pool_factory
from agent.tools import set_clients_factory
from tests.fakes import FakePool, install_fake_clients
from tests.test_graph_analyse import extract_all, faithful_writer
from tests.test_graph_intake import AMBIGUOUS, PLAN, RESOLVED

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app():
    pool = FakePool(
        {
            "IntakeAssessment": [AMBIGUOUS, RESOLVED],
            "SearchPlan": [PLAN],
            "BatchExtraction": [extract_all],
            "BriefNarrative": [faithful_writer],
        }
    )
    set_pool_factory(lambda: pool)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    # The app refreshes clients when settings change, so install fakes after the first run.
    install_fake_clients()
    yield at
    set_pool_factory(None)
    set_clients_factory(None)


def _click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception


def test_full_flow_through_both_pauses(app):
    at = app
    assert not at.exception
    at.text_input[0].set_value("Engineer, Texas")
    _click(at, "Build market brief")
    assert any("A few details first" in m.value for m in at.markdown)

    for box in at.text_input:
        box.set_value("software" if "engineer" in box.label.lower() else "Austin")
    _click(at, "Continue")
    assert any("Review the search plan" in m.value for m in at.markdown)
    _click(at, "Search")
    assert any("Market brief for" in m.value for m in at.markdown)
    assert [t.label for t in at.tabs] == [
        "Insights",
        "Skills and pay",
        "Employers",
        "Evidence",
        "Run notes",
    ]
    assert any("relevant postings" in m.value and "tms-figures" in m.value for m in at.markdown)


def test_empty_request_shows_a_warning(app):
    at = app
    _click(at, "Build market brief")
    assert at.warning and "Enter a role" in at.warning[0].value
