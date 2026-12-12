from __future__ import annotations
import os

import re
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MINILM_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MINILM_EMBEDDING_DIM = 384

_VERSION_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _version_token(value: str) -> str:
    token = _VERSION_TOKEN_RE.sub("-", value.strip())
    return token.strip("-") or "unknown"


def build_index_version(
    *,
    embedding_model: str,
    embedding_revision: str,
    embedding_dim: int,
    embedding_normalized: bool,
    chunking_version: str,
    text_normalization_version: str,
    embedding_input_policy: str,
) -> str:
    normalization = "true" if embedding_normalized else "false"
    return (
        f"{_version_token(embedding_model)}"
        f"__rev-{_version_token(embedding_revision)}"
        f"__dim{embedding_dim}"
        f"__norm-{normalization}"
        f"__chunk-{_version_token(chunking_version)}"
        f"__textnorm-{_version_token(text_normalization_version)}"
        f"__input-{_version_token(embedding_input_policy)}"
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Trail API"
    app_version: str = "0.1.0"
    environment: str = "development"
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    database_url: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    data_dir: str = "./data"

    arxiv_base_url: str = "https://export.arxiv.org/api/query"
    arxiv_timeout_seconds: float = 15.0
    arxiv_max_retries: int = 2

    ingestion_deadline_seconds: float = 120.0
    ingestion_cancel_grace_seconds: float = 0.25
    ingestion_kill_grace_seconds: float = 1.0
    processing_stale_seconds: float = 600.0

    retrieval_candidate_limit: int = 10

    embedding_model: Literal["all-MiniLM-L6-v2"] = MINILM_EMBEDDING_MODEL
    embedding_revision: str = "unknown"
    embedding_dim: Literal[384] = MINILM_EMBEDDING_DIM
    embedding_normalized: bool = True
    embedding_input_policy: str = "plain-text"
    chunking_version: str = "v1"
    text_normalization_version: str = "v1"
    index_version_override: str | None = None

    llm_provider: str = "gemini"
    llm_model: str = "gemini"
    prompt_version: str = "v1"

    rag_services_factory: str = "rag.services:build_services"

    @property
    def index_version(self) -> str:
        if self.index_version_override:
            return self.index_version_override
        return build_index_version(
            embedding_model=self.embedding_model,
            embedding_revision=self.embedding_revision,
            embedding_dim=self.embedding_dim,
            embedding_normalized=self.embedding_normalized,
            chunking_version=self.chunking_version,
            text_normalization_version=self.text_normalization_version,
            embedding_input_policy=self.embedding_input_policy,
        )


@lru_cache
def get_settings() -> Settings:
    url = os.getenv("DATABASE_URL")
    env = os.getenv("ENVIRONMENT")
    allow_sqlite = os.getenv("ALLOW_SQLITE")
    if url:
        return Settings(database_url=url)
    # If environment variables are explicitly set, enforce the rule
    if env is not None and allow_sqlite is not None:
        if env != "test" or not allow_sqlite:
            raise RuntimeError(
                "DATABASE_URL environment variable not set and "
                "SQLite is not allowed in this environment. "
                "Set ENVIRONMENT=test and ALLOW_SQLITE=true, "
                "or provide DATABASE_URL."
            )
        # allowed: test env with sqlite
        return Settings(database_url="sqlite://")
    # No env vars set: fall back to sqlite (development default)
    return Settings(database_url="sqlite://")
