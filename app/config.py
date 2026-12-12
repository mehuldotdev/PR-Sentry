"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration for PR-Sentry."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM & Embeddings
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", description="Gemini reasoning model")
    embedding_model: str = Field(default="gemini-embedding-001", description="Gemini embedding model")
    embedding_dim: int = Field(default=768, description="Vector embedding dimension")

    # Database
    database_url: str = Field(
        default="postgresql://prsentry:prsentry@localhost:5432/prsentry",
        description="PostgreSQL connection DSN",
    )

    # GitHub Integration
    github_webhook_secret: str = Field(
        default="dev_webhook_secret_change_me",
        description="HMAC-SHA256 secret for X-Hub-Signature-256 verification",
    )
    github_token: str = Field(
        default="",
        description="Optional GitHub PAT for publishing PR review comments",
    )

    # Agent & Retrieval Tuning
    max_grader_iterations: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Maximum retrieval refinement loops in grader_node",
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        description="Reciprocal Rank Fusion constant k",
    )
    log_level: str = Field(default="INFO", description="Application log level")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
