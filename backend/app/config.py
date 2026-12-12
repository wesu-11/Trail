from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/trail"
    data_dir: str = "./data"

    arxiv_base_url: str = "https://export.arxiv.org/api/query"
    arxiv_timeout_seconds: float = 15.0
    arxiv_max_retries: int = 2

    ingestion_deadline_seconds: float = 120.0
    processing_stale_seconds: float = 600.0

    retrieval_candidate_limit: int = 10

    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_revision: str = "unknown"
    embedding_dim: int = 384
    embedding_normalized: bool = True
    index_version: str = "minilm-l6-v2__dim384__chunk-v1"
    chunking_version: str = "v1"

    llm_provider: str = "gemini"
    llm_model: str = "gemini"
    prompt_version: str = "v1"

    rag_services_factory: str = "rag.services:build_services"


@lru_cache
def get_settings() -> Settings:
    return Settings()
