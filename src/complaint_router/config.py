"""Application settings loaded from environment variables or a local .env file.

The application intentionally starts even when OPENROUTER_API_KEY is unset so
offline stub mode, unit tests, and degraded /health checks work without secrets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "your_key_here",
        "changeme",
        "placeholder",
        "replace_me",
        "test-key",
    }
)


class Settings(BaseSettings):
    """Runtime configuration for Complaint Router & Agent Copilot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    provider_mode: Literal["stub", "live"] = Field(
        default="stub",
        description="Use deterministic offline 'stub' providers ($0) or 'live' OpenRouter APIs.",
    )
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        description="Single OpenRouter API key for Jev Decisions API and Drafting LLM.",
    )
    jev_model: str = Field(default="typesafe/jev-1.14")
    draft_model: str = Field(default="openai/gpt-4o-mini")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    prompt_version: str = Field(default="v1.0")
    default_client_id: str = Field(default="acme_support")
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/complaint_router"
    )
    configs_dir: Path = Field(default=Path("configs/clients"))
    samples_dir: Path = Field(default=Path("data/samples"))
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    @property
    def has_live_api_key(self) -> bool:
        """Return True iff a non-placeholder OpenRouter API key is configured."""
        if self.openrouter_api_key is None:
            return False
        raw = self.openrouter_api_key.get_secret_value().strip()
        return bool(raw) and raw.lower() not in _PLACEHOLDER_KEYS
