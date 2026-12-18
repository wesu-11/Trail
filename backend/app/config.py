from __future__ import annotations

import json
import logging
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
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

    # Anonymous browser-session libraries. The cookie is a browser-session
    # cookie (no Max-Age/Expires) so a fresh browser session always starts
    # with a new, empty library, while refreshes/navigation keep the same
    # session. Server-side rows expire after ``session_ttl_hours`` of
    # inactivity (sliding, based on last_seen_at).
    session_cookie_name: str = "trail_session"
    # None = derive from environment/CORS origins in the *_effective
    # properties below. Production (cross-origin Pages -> Railway) sets
    # SESSION_COOKIE_SECURE=true and SESSION_COOKIE_SAMESITE=none.
    session_cookie_secure: bool | None = None
    session_cookie_samesite: Literal["lax", "strict", "none"] | None = None
    session_ttl_hours: float = 24.0
    session_cleanup_batch_size: int = 100
    # Minimum seconds between opportunistic expired-session sweeps in a
    # process (0 = sweep on every session-establishing request, for tests).
    session_cleanup_interval_seconds: float = 60.0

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

    # Durable PostgreSQL job queue + in-process ingestion worker.  The worker
    # shares the already-loaded embedding model with Search/Ask (no second
    # torch copy), so concurrency stays at 1 on a ~1 GB host: extra workers
    # only double extraction buffers while contending for the same CPU and
    # inference semaphore.  ``ingestion_worker_enabled=false`` leaves jobs
    # queued (used by tests that drive the worker manually).
    ingestion_worker_enabled: bool = True
    ingestion_concurrency: int = 1
    ingestion_poll_interval_seconds: float = 1.0
    # A running job's lease must outlive the ingestion deadline plus slack
    # for extraction stages that cannot be cancelled mid-flight.
    ingestion_lease_seconds: float = 300.0
    ingestion_max_attempts: int = 3
    ingestion_retry_backoff_seconds: float = 30.0
    ingestion_retry_max_backoff_seconds: float = 600.0
    ingestion_reaper_interval_seconds: float = 30.0
    ingestion_shutdown_grace_seconds: float = 10.0

    retrieval_candidate_limit: int = 10
    # Ask context selection.  The token budget is measured with the RAG
    # service's tokenizer against the fully rendered prompt; the defaults keep
    # the previous 8 chunks / 6000 tokens.  One bounded repair is attempted
    # only for a partially validated answer (some claims verified, some
    # rejected); every repaired claim is revalidated against the same evidence.
    ask_context_max_chunks: int = 8
    ask_context_token_budget: int = 6000
    answer_repair_enabled: bool = True

    embedding_model: Literal["all-MiniLM-L6-v2"] = MINILM_EMBEDDING_MODEL
    embedding_revision: str = MINILM_EMBEDDING_REVISION
    embedding_dim: Literal[384] = MINILM_EMBEDDING_DIM
    embedding_normalized: bool = True
    embedding_input_policy: str = "plain-text"
    # Must match rag.ingestion.config.DEFAULT_CHUNKING_VERSION. v4 changed
    # chunk boundaries, so it is part of index_version and papers indexed
    # with an older version must be re-ingested before they are searchable.
    chunking_version: str = "v4"
    text_normalization_version: str = "v1"
    # When set, used verbatim as index_version: derived inputs (including
    # chunking_version) then no longer invalidate stored indexes, so the
    # operator must rotate this value when they change. See
    # docs/ingestion.md ("Index version override").
    index_version_override: str | None = None
    # Embedding model lifecycle (see docs/ingestion.md "Embedding model
    # lifecycle"): asynchronous warm-up at startup, on-disk weights cache,
    # torch thread cap (0 = auto from CPU affinity, at most 4), and the
    # bound on concurrent encodes in one process.
    embedding_warm_up: bool = True
    embedding_cache_dir: str | None = None
    embedding_torch_threads: int = 0
    embedding_inference_concurrency: int = 4

    # PostgreSQL connection pool configuration.
    # These values are tuned for Supabase (∼50–100 conn limit on free/Pro plans)
    # and keep headroom for the in-process ingestion worker when enabled.
    pg_pool_size: int = 5
    pg_max_overflow: int = 10

    llm_provider: str = "gemini"
    # A real Gemini model ID (the resource name without the ``models/`` prefix
    # also works).  Kept in sync with rag.generation.DEFAULT_MODEL; the backend
    # must not import the rag package from its configuration.
    llm_model: str = "gemini-3.5-flash-lite"
    # SecretStr so the key is masked in reprs/logs/serialized dumps.  Empty or
    # whitespace-only values (the placeholder in .env.example) normalize to
    # None, i.e. "not configured" -- never a usable credential.
    gemini_api_key: SecretStr | None = None
    # Per-attempt Gemini read timeout and bounded retry budget.  The total
    # generation deadline (attempts + backoff) is derived in the provider;
    # retries honor Retry-After but never sleep past that deadline, and
    # permanent failures (auth/config) are never retried.
    llm_timeout_seconds: float = 30.0
    llm_max_attempts: int = 2
    llm_retry_backoff_seconds: float = 1.0
    llm_retry_max_backoff_seconds: float = 8.0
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

    @field_validator("session_cookie_samesite", mode="before")
    @classmethod
    def _normalize_samesite(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().lower()
            return normalized or None
        return value

    @field_validator("session_cookie_name", mode="before")
    @classmethod
    def _normalize_cookie_name(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or "trail_session"
        return value

    @model_validator(mode="after")
    def _validate_session_settings(self) -> Settings:
        if self.session_ttl_hours <= 0:
            raise ValueError("SESSION_TTL_HOURS must be greater than zero.")
        if self.session_cleanup_batch_size < 1:
            raise ValueError("SESSION_CLEANUP_BATCH_SIZE must be at least 1.")
        if self.session_cleanup_interval_seconds < 0:
            raise ValueError("SESSION_CLEANUP_INTERVAL_SECONDS must not be negative.")
        if self.ingestion_concurrency != 1:
            raise ValueError(
                "INGESTION_CONCURRENCY must be 1; the in-process worker shares "
                "the API process embedding model and extraction memory."
            )
        if self.ingestion_poll_interval_seconds <= 0:
            raise ValueError(
                "INGESTION_POLL_INTERVAL_SECONDS must be greater than zero."
            )
        if self.ingestion_lease_seconds <= 0:
            raise ValueError("INGESTION_LEASE_SECONDS must be greater than zero.")
        if self.ingestion_max_attempts < 1:
            raise ValueError("INGESTION_MAX_ATTEMPTS must be at least 1.")
        if self.ingestion_retry_backoff_seconds < 0:
            raise ValueError("INGESTION_RETRY_BACKOFF_SECONDS must not be negative.")
        if self.ingestion_retry_max_backoff_seconds < 0:
            raise ValueError(
                "INGESTION_RETRY_MAX_BACKOFF_SECONDS must not be negative."
            )
        if self.ingestion_reaper_interval_seconds <= 0:
            raise ValueError(
                "INGESTION_REAPER_INTERVAL_SECONDS must be greater than zero."
            )
        if self.ingestion_shutdown_grace_seconds < 0:
            raise ValueError("INGESTION_SHUTDOWN_GRACE_SECONDS must not be negative.")
        if self.ask_context_max_chunks < 1:
            raise ValueError("ASK_CONTEXT_MAX_CHUNKS must be at least 1.")
        if self.ask_context_token_budget < 1:
            raise ValueError("ASK_CONTEXT_TOKEN_BUDGET must be at least 1.")
        if not math.isfinite(self.llm_timeout_seconds) or self.llm_timeout_seconds <= 0:
            raise ValueError(
                "LLM_TIMEOUT_SECONDS must be a finite value greater than zero."
            )
        if self.llm_max_attempts < 1:
            raise ValueError("LLM_MAX_ATTEMPTS must be at least 1.")
        if self.llm_max_attempts > 10:
            raise ValueError(
                "LLM_MAX_ATTEMPTS must be at most 10; generation retries are "
                "bounded to avoid retry storms and duplicate token spend."
            )
        if (
            not math.isfinite(self.llm_retry_backoff_seconds)
            or self.llm_retry_backoff_seconds < 0
        ):
            raise ValueError(
                "LLM_RETRY_BACKOFF_SECONDS must be finite and not negative."
            )
        if (
            not math.isfinite(self.llm_retry_max_backoff_seconds)
            or self.llm_retry_max_backoff_seconds < 0
        ):
            raise ValueError(
                "LLM_RETRY_MAX_BACKOFF_SECONDS must be finite and not negative."
            )
        # Browsers reject SameSite=None cookies without Secure; an explicit
        # secure=false + samesite=none is a configuration error, not a
        # silently-different runtime behavior. (samesite=none with secure
        # unset still derives Secure=True via the middleware.)
        if (
            self.session_cookie_samesite_effective == "none"
            and self.session_cookie_secure is False
        ):
            raise ValueError(
                "SESSION_COOKIE_SAMESITE=none requires "
                "SESSION_COOKIE_SECURE=true; browsers reject SameSite=None "
                "cookies without the Secure attribute."
            )
        # Secure+Lax/Strict cannot persist cross-site (Pages -> Railway
        # cookies are withheld): warn loudly instead of failing obscurely
        # as mysteriously empty libraries. Same-site deployments may
        # legitimately use Lax, hence a warning rather than an error.
        if self.session_cookie_secure_effective and (
            self.session_cookie_samesite_effective in {"lax", "strict"}
        ):
            for origin in self.cors_origins or []:
                lowered = str(origin).strip().lower()
                if (
                    lowered.startswith("https://")
                    and "localhost" not in lowered
                    and "127.0.0.1" not in lowered
                ):
                    logging.getLogger("trail").warning(
                        "Cookie is Secure but SameSite=%s while HTTPS CORS "
                        "origins are configured: cross-site deployments "
                        "need SESSION_COOKIE_SAMESITE=none or sessions will "
                        "not persist.",
                        self.session_cookie_samesite_effective,
                    )
                    break
        return self

    @property
    def session_cookie_secure_effective(self) -> bool:
        """Whether the session cookie requires HTTPS.

        Explicit ``SESSION_COOKIE_SECURE`` wins. Otherwise HTTPS is required
        in non-development environments and whenever a non-localhost HTTPS
        CORS origin is configured (the Cloudflare Pages -> Railway shape),
        while plain local development stays usable over http://localhost.
        """

        if self.session_cookie_secure is not None:
            return bool(self.session_cookie_secure)
        environment = (self.environment or "").strip().lower()
        if environment in {"production", "prod", "staging"}:
            return True
        for origin in self.cors_origins or []:
            lowered = str(origin).strip().lower()
            if (
                lowered.startswith("https://")
                and "localhost" not in lowered
                and "127.0.0.1" not in lowered
            ):
                return True
        return False

    @property
    def session_cookie_samesite_effective(self) -> str:
        if self.session_cookie_samesite:
            return str(self.session_cookie_samesite).strip().lower()
        return "none" if self.session_cookie_secure_effective else "lax"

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
