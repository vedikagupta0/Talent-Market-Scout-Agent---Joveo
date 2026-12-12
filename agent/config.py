"""Runtime settings loaded from environment variables and a .env file.

The .env file is searched for in the working directory first, then in each
parent folder, so keys can live outside the repository.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from dotenv import find_dotenv
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _env_file() -> str | None:
    found = find_dotenv(usecwd=True)
    return found or None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    jsearch_api_key: SecretStr | None = None
    jsearch_monthly_credits: int = Field(default=200, ge=1)
    jsearch_max_credits_per_run: int = Field(default=20, ge=1, le=100)
    company_boards_file: Path = Path("data/company_boards.yaml")

    groq_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None

    llm_pool: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "groq:openai/gpt-oss-120b",
            "groq:qwen/qwen3.8-27b",
            "groq:openai/gpt-oss-20b",
            "google_genai:gemini-3.5-flash-lite",
            "google_genai:gemini-3.8-flash",
        ]
    )

    llm_timeout_seconds: float = Field(default=60.0, ge=5, le=300)
    llm_max_wait_seconds: float = Field(default=45.0, ge=0, le=600)
    llm_cache: bool = False
    llm_batch_token_budget: int = Field(default=3500, ge=1000, le=100_000)
    llm_parallel_batches: int = Field(default=2, ge=1, le=16)
    # Free tier limits per model, as provider=limit pairs. The pool paces calls to fit.
    llm_tokens_per_minute: str = "groq=7500,google_genai=200000"
    llm_requests_per_minute: str = "groq=28,google_genai=8"

    def provider_limits(self, field_value: str) -> dict[str, int]:
        limits = {}
        for part in field_value.split(","):
            name, _, value = part.partition("=")
            if name.strip() and value.strip().isdigit():
                limits[name.strip()] = int(value)
        return limits

    default_days: int = Field(default=7, ge=1, le=30)
    default_target_postings: int = Field(default=120, ge=20, le=500)
    approve_plan: bool = True

    default_country: str = "in"
    display_timezone: str = "Asia/Kolkata"
    min_relevant_postings: int = Field(default=30, ge=1)
    max_fetch_retries: int = Field(default=2, ge=0, le=5)
    max_postings: int = Field(default=250, ge=10, le=2000)
    batch_max_postings: int = Field(default=50, ge=5, le=200)
    max_clarify_rounds: int = Field(default=2, ge=1, le=5)

    offline: bool = False
    # Keep runs and long term memory in SQLite under cache_dir, so they survive restarts.
    persist: bool = True
    cache_dir: Path = Path(".cache")
    fixtures_dir: Path = Path("fixtures")

    @field_validator("llm_pool", mode="before")
    @classmethod
    def _split_pool(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("default_country")
    @classmethod
    def _lower_country(cls, value: str) -> str:
        return value.strip().lower()

    @property
    def has_jsearch(self) -> bool:
        return bool(self.jsearch_api_key and self.jsearch_api_key.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
