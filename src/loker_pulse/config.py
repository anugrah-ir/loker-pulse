"""Application configuration loaded from environment variables and `.env`."""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed pipeline configuration sourced from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "openai"] = "gemini"
    gemini_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    db_path: Path = Path("data/loker_pulse.duckdb")

    usd_to_idr_rate: float = Field(default=16200.0, gt=0)
    scrape_delay_min_sec: float = Field(default=2.0, ge=0)
    scrape_delay_max_sec: float = Field(default=5.0, ge=0)
    llm_request_delay_sec: float = Field(default=4.0, ge=0)
    llm_max_concurrency: int = Field(default=1, ge=1, le=16)
    llm_max_extract_attempts: int = Field(default=3, ge=1, le=10)
    pipeline_admin_token: str = ""

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @model_validator(mode="after")
    def _validate_delay_bounds(self) -> "Settings":
        if self.scrape_delay_max_sec < self.scrape_delay_min_sec:
            raise ValueError(
                "scrape_delay_max_sec must be greater than or equal to scrape_delay_min_sec"
            )
        return self


def get_settings() -> Settings:
    """Return an application Settings instance resolved from current environment."""
    return Settings()
