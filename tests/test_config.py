from agent.config import Settings


def test_pool_parses_comma_separated_string(monkeypatch):
    monkeypatch.setenv("LLM_POOL", "groq:a, google_genai:b ,")
    settings = Settings(_env_file=None)
    assert settings.llm_pool == ["groq:a", "google_genai:b"]


def test_country_is_lowercased(monkeypatch):
    monkeypatch.setenv("DEFAULT_COUNTRY", " IN ")
    assert Settings(_env_file=None).default_country == "in"


def test_has_adzuna_requires_both_keys(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    assert Settings(_env_file=None).has_adzuna is False
    monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    assert Settings(_env_file=None).has_adzuna is True
