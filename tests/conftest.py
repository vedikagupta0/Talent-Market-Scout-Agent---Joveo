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
