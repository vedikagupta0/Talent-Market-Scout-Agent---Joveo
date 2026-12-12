import json
from pathlib import Path

import httpx
import pytest

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture
def jsearch_payload() -> dict:
    return json.loads((FIXTURES / "jsearch" / "data_analyst_in_bangalore_in.json").read_text())


def mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _isolate_settings():
    """The CLI writes options into os.environ; undo that after every test."""
    import os

    from agent.config import get_settings

    saved = {name: os.environ.get(name) for name in ("OFFLINE", "MAX_POSTINGS")}
    get_settings.cache_clear()
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _no_disk_persistence(monkeypatch):
    """Tests use in memory checkpoints and stores, never the SQLite files in .cache."""
    monkeypatch.setenv("PERSIST", "false")
