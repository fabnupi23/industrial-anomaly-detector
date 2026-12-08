"""Typed settings loaded from ``IAD_*`` environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="IAD_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    environment: Literal["development", "test", "production"] = "development"

    # --- Storage -------------------------------------------------------------------
    data_dir: Path = Path("data")
    runs_dir: Path = Path("runs")
    models_dir: Path = Path("models")

    # --- API -----------------------------------------------------------------------
    api_keys: Annotated[list[SecretStr], NoDecode] = Field(
        default_factory=list,
        description="Accepted X-API-Key values; required in production, optional otherwise",
    )
    max_rows: int = Field(default=20_000, ge=10, le=1_000_000)
    cors_origins: list[str] = Field(default_factory=list)

    # --- Model integrity -----------------------------------------------------------
    model_signing_key: SecretStr | None = Field(
        default=None,
        description="When set, bundles are signed on save and unsigned or tampered bundles "
        "are refused on load (HMAC-SHA256 over the manifest)",
    )

    # --- Dashboard -----------------------------------------------------------------
    api_url: str | None = Field(
        default=None, description="Scoring API used by the dashboard; local models otherwise"
    )
    dashboard_api_key: SecretStr | None = Field(
        default=None, description="X-API-Key the dashboard sends to the scoring API"
    )
    leaderboard_file: Path = Path("docs/results/leaderboard.json")

    log_level: str = "INFO"
    log_json: bool = True

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, value: object) -> object:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("api_keys")
    @classmethod
    def _strong_keys(cls, value: list[SecretStr]) -> list[SecretStr]:
        for key in value:
            if len(key.get_secret_value()) < 24:
                raise ValueError("API keys must be at least 24 characters long")
        return value

    @field_validator("model_signing_key")
    @classmethod
    def _strong_signing_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 32:
            raise ValueError("the model signing key must be at least 32 characters long")
        return value

    @model_validator(mode="after")
    def _production_guards(self) -> Settings:
        if self.environment == "production" and not self.api_keys:
            raise ValueError("IAD_API_KEYS is required in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
