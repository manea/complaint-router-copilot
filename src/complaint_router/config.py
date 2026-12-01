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
    database_backend: Literal["memory", "sqlite", "postgres"] = Field(
        default="memory",
        description="Storage/retrieval backend ('memory', 'sqlite', or 'postgres' with pgvector).",
    )
    embeddings_backend: Literal["hash", "bge"] = Field(
        default="hash",
        description="Embedding model backend ('hash' deterministic 384-d or 'bge' CPU model).",
    )
    hybrid_alpha: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Weight on dense cosine similarity vs lexical BM25 in hybrid recall.",
    )
    cors_allow_origins: str = Field(
        default=(
            "http://localhost:3000,http://127.0.0.1:3000,"
            "http://localhost:5173,http://127.0.0.1:5173,"
            "http://127.0.0.1:5175,http://127.0.0.1:5176"
        ),
        description="Comma-separated browser origins allowed by CORS middleware.",
    )
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        description="Single OpenRouter API key for Jev Decisions API and Drafting LLM.",
    )
    openrouter_base_url: str = Field(default="https://openrouter.ai")
    provider_timeout_s: float = Field(default=30.0, gt=0.0, le=120.0)
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    jev_model: str = Field(default="typesafe/jev-1.14")
    draft_model: str = Field(default="openai/gpt-4o-mini")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    prompt_version: str = Field(default="v1.0")
    default_client_id: str = Field(default="acme_support")
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/complaint_router"
    )
    sqlite_path: Path = Field(default=Path("data/local_store.sqlite3"))
    configs_dir: Path = Field(default=Path("configs/clients"))
    samples_dir: Path = Field(default=Path("data/samples"))
    seed_demo_tickets: bool = Field(
        default=False,
        description="When True, seed sample workspace tickets on boot if queue is empty.",
    )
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

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS_ALLOW_ORIGINS into stripped origin entries."""
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]
