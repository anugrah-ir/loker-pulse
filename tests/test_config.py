"""Tests for application configuration management."""

from pathlib import Path

import pytest
from pydantic import ValidationError


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings should load sensible defaults when env vars are unset."""
    for var in (
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "LLM_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "DB_PATH",
        "USD_TO_IDR_RATE",
        "SCRAPE_DELAY_MIN_SEC",
        "SCRAPE_DELAY_MAX_SEC",
        "LLM_REQUEST_DELAY_SEC",
    ):
        monkeypatch.delenv(var, raising=False)

    from loker_pulse.config import Settings

    settings = Settings(_env_file=None)
    assert settings.llm_provider == "gemini"
    assert settings.gemini_api_key == ""
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.db_path == Path("data/loker_pulse.duckdb")
    assert settings.usd_to_idr_rate == 16200.0
    assert settings.scrape_delay_min_sec == 2.0
    assert settings.scrape_delay_max_sec == 5.0
    assert settings.llm_request_delay_sec == 4.0


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Environment variables should override default configuration values."""
    custom_db = tmp_path / "custom.duckdb"
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("DB_PATH", str(custom_db))
    monkeypatch.setenv("USD_TO_IDR_RATE", "16500")
    monkeypatch.setenv("SCRAPE_DELAY_MIN_SEC", "1.5")
    monkeypatch.setenv("SCRAPE_DELAY_MAX_SEC", "3.5")
    monkeypatch.setenv("LLM_REQUEST_DELAY_SEC", "0.5")

    from loker_pulse.config import get_settings

    settings = get_settings()
    assert settings.llm_provider == "openai"
    assert settings.openai_api_key == "sk-test-123"
    assert settings.openai_base_url == "https://example.invalid/v1"
    assert settings.llm_model == "gpt-4o-mini"
    assert settings.db_path == custom_db
    assert settings.usd_to_idr_rate == 16500.0
    assert settings.scrape_delay_min_sec == 1.5
    assert settings.scrape_delay_max_sec == 3.5
    assert settings.llm_request_delay_sec == 0.5


def test_settings_rejects_invalid_delay_range() -> None:
    """Max scrape delay must not be smaller than min scrape delay."""
    from loker_pulse.config import Settings

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            scrape_delay_min_sec=5.0,
            scrape_delay_max_sec=2.0,
        )
