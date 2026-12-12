from agent.config import Settings


def test_pool_parses_comma_separated_string(monkeypatch):
    monkeypatch.setenv("LLM_POOL", "groq:a, google_genai:b ,")
    settings = Settings(_env_file=None)
    assert settings.llm_pool == ["groq:a", "google_genai:b"]


def test_country_is_lowercased(monkeypatch):
    monkeypatch.setenv("DEFAULT_COUNTRY", " IN ")
    assert Settings(_env_file=None).default_country == "in"


def test_has_jsearch_needs_a_non_empty_key(monkeypatch):
    monkeypatch.setenv("JSEARCH_API_KEY", "  ")
    assert Settings(_env_file=None).has_jsearch is False
    monkeypatch.setenv("JSEARCH_API_KEY", "abc")
    assert Settings(_env_file=None).has_jsearch is True


def test_defaults_fit_free_jsearch_plan(monkeypatch):
    for name in ("JSEARCH_MONTHLY_CREDITS", "JSEARCH_MAX_CREDITS_PER_RUN", "MAX_POSTINGS"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)
    assert settings.jsearch_max_credits_per_run <= settings.jsearch_monthly_credits
    assert settings.max_postings == 250
