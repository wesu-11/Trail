from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

MINILM_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MINILM_EMBEDDING_DIM = 384
# Pinned Hugging Face revision of sentence-transformers/all-MiniLM-L6-v2.
# Kept in sync with rag.embeddings.MINILM_MODEL_REVISION (the backend must not
# import the rag package from its configuration).
MINILM_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

_VERSION_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def resolve_env_file() -> Path:
    """Return the repository-root ``.env`` path, independent of the CWD.

    ``backend/app/config.py`` lives two levels below the repository root, so
    anchoring to ``__file__`` makes the same file load whether the process is
    started by Uvicorn from ``backend/``, from the repository root, or by
    Alembic (whose ``env.py`` imports :func:`get_settings`).
    """

    return Path(__file__).resolve().parents[2] / ".env"


# Backwards-friendly alias; kept as a value computed once at import time.
DEFAULT_ENV_FILE = resolve_env_file()
default_env_file = resolve_env_file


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
        env_file=str(DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Trail API"
    app_version: str = "0.1.0"
    environment: str = "development"
    api_prefix: str = "/api/v1"
    # NoDecode lets a plain comma-separated CORS_ORIGINS value (as documented
    # in the root .env.example) reach the validator instead of being forced
    # through JSON decoding by pydantic-settings.
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"]
    )

    database_url: str = ""
    data_dir: str = "./data"

    arxiv_base_url: str = "https://export.arxiv.org/api/query"
    arxiv_timeout_seconds: float = 15.0
    arxiv_connect_timeout_seconds: float = 5.0
    arxiv_max_retries: int = 2
    arxiv_user_agent: str = "Trail/0.1 (academic research assistant)"
    # arXiv asks for at most one request every three seconds on one connection.
    arxiv_min_request_interval_seconds: float = 3.0

    ingestion_deadline_seconds: float = 120.0
    ingestion_cancel_grace_seconds: float = 0.25
    ingestion_kill_grace_seconds: float = 1.0
    processing_stale_seconds: float = 600.0

    retrieval_candidate_limit: int = 10

    embedding_model: Literal["all-MiniLM-L6-v2"] = MINILM_EMBEDDING_MODEL
    embedding_revision: str = MINILM_EMBEDDING_REVISION
    embedding_dim: Literal[384] = MINILM_EMBEDDING_DIM
    embedding_normalized: bool = True
    embedding_input_policy: str = "plain-text"
    # Must match rag.ingestion.config.DEFAULT_CHUNKING_VERSION.
    chunking_version: str = "v2"
    text_normalization_version: str = "v1"
    index_version_override: str | None = None

    llm_provider: str = "gemini"
    # A real Gemini model ID (the resource name without the ``models/`` prefix
    # also works).  Kept in sync with rag.generation.DEFAULT_MODEL; the backend
    # must not import the rag package from its configuration.
    llm_model: str = "gemini-3.5-flash-lite"
    # SecretStr so the key is masked in reprs/logs/serialized dumps.  Empty or
    # whitespace-only values (the placeholder in .env.example) normalize to
    # None, i.e. "not configured" -- never a usable credential.
    gemini_api_key: SecretStr | None = None
    # v2: strict verbatim/contiguous quote instructions in rag.context.
    prompt_version: str = "v2"

    rag_services_factory: str = "rag.services:build_services"

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _normalize_gemini_api_key(cls, value: Any) -> Any:
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        raw = raw.strip()
        return SecretStr(raw) if raw else None

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_llm_provider(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().lower()
            return normalized or "gemini"
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> Any:
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            if text.startswith("["):
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
                return parsed
            return [item.strip() for item in text.split(",") if item.strip()]
        return value

    @property
    def has_gemini_api_key(self) -> bool:
        return self.gemini_api_key is not None and bool(
            self.gemini_api_key.get_secret_value().strip()
        )

    def get_gemini_api_key(self) -> str:
        """Return the configured Gemini key, or ``""`` when unset.

        Callers must never log the return value.
        """

        if self.gemini_api_key is None:
            return ""
        return self.gemini_api_key.get_secret_value().strip()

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


def _sqlite_is_allowed() -> bool:
    environment = (os.getenv("ENVIRONMENT") or "").strip().lower()
    allow_sqlite = (os.getenv("ALLOW_SQLITE") or "").strip().lower()
    return environment == "test" and allow_sqlite == "true"


@lru_cache
def get_settings() -> Settings:
    # Settings() sources values from the process environment first and then
    # from the repository-root .env file (see resolve_env_file), regardless of
    # the process working directory.  Reading DATABASE_URL only from
    # os.environ here would ignore a .env-only configuration.
    settings = Settings(_env_file=resolve_env_file())
    if settings.database_url:
        return settings
    if _sqlite_is_allowed():
        return settings.model_copy(update={"database_url": "sqlite://"})
    raise RuntimeError(
        "DATABASE_URL environment variable not set and SQLite is not allowed. "
        "Set ENVIRONMENT=test and ALLOW_SQLITE=true, or provide DATABASE_URL."
    )
