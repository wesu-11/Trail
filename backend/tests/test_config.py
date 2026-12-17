from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr

from app import config as app_config
from app.config import Settings, get_settings, resolve_env_file
from app.db import create_engine_and_session_factory

_REPO_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_ENV_VARS = {
    "DATABASE_URL",
    "ENVIRONMENT",
    "GEMINI_API_KEY",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_ATTEMPTS",
    "LLM_RETRY_BACKOFF_SECONDS",
    "LLM_RETRY_MAX_BACKOFF_SECONDS",
    "ASK_CONTEXT_MAX_CHUNKS",
    "ASK_CONTEXT_TOKEN_BUDGET",
    "ANSWER_REPAIR_ENABLED",
    "CORS_ORIGINS",
    "DATA_DIR",
}


@pytest.fixture(autouse=True)
def isolated_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[None]:
    get_settings.cache_clear()
    for name in (
        "DATABASE_URL",
        "ENVIRONMENT",
        "ALLOW_SQLITE",
        "GEMINI_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_TIMEOUT_SECONDS",
        "LLM_MAX_ATTEMPTS",
        "LLM_RETRY_BACKOFF_SECONDS",
        "LLM_RETRY_MAX_BACKOFF_SECONDS",
        "ASK_CONTEXT_MAX_CHUNKS",
        "ASK_CONTEXT_TOKEN_BUDGET",
        "ANSWER_REPAIR_ENABLED",
        "CORS_ORIGINS",
        "DATA_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    # Isolate from any real repository-root .env on the developer machine:
    # point the resolver at a missing temp file unless a test overrides it.
    missing_env = tmp_path / "absent.env"
    monkeypatch.setattr(app_config, "resolve_env_file", lambda: missing_env)
    yield
    get_settings.cache_clear()


def test_uses_database_url_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:pass@host/db")
    settings = get_settings()
    assert settings.database_url == "postgresql+psycopg://user:pass@host/db"


def test_uses_database_url_even_when_sqlite_flags_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:pass@host/db")
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ALLOW_SQLITE", "true")
    settings = get_settings()
    assert settings.database_url == "postgresql+psycopg://user:pass@host/db"


def test_fails_closed_when_no_database_url_and_no_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(RuntimeError, match="DATABASE_URL environment variable not set"):
        get_settings()


@pytest.mark.parametrize(
    ("environment", "allow_sqlite"),
    [
        ("test", None),
        (None, "true"),
        ("production", "true"),
        ("development", "true"),
        ("test", "false"),
        ("test", "0"),
        ("test", "no"),
        ("test", ""),
    ],
)
def test_fails_closed_when_sqlite_not_explicitly_allowed(
    monkeypatch: pytest.MonkeyPatch,
    environment: str | None,
    allow_sqlite: str | None,
) -> None:
    if environment is not None:
        monkeypatch.setenv("ENVIRONMENT", environment)
    if allow_sqlite is not None:
        monkeypatch.setenv("ALLOW_SQLITE", allow_sqlite)
    with pytest.raises(RuntimeError, match="DATABASE_URL environment variable not set"):
        get_settings()


def test_allows_sqlite_only_with_test_and_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ALLOW_SQLITE", "true")
    settings = get_settings()
    assert settings.database_url == "sqlite://"


def test_allows_sqlite_with_uppercase_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "TEST")
    monkeypatch.setenv("ALLOW_SQLITE", "TRUE")
    settings = get_settings()
    assert settings.database_url == "sqlite://"


def test_empty_database_url_without_allowed_sqlite_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ALLOW_SQLITE", "true")
    with pytest.raises(RuntimeError, match="DATABASE_URL environment variable not set"):
        get_settings()


def test_engine_factory_rejects_empty_database_url() -> None:
    with pytest.raises(RuntimeError, match="empty database URL"):
        create_engine_and_session_factory("")


# -- Gemini secret handling ---------------------------------------------------


def test_gemini_api_key_is_secret_and_masked() -> None:
    settings = Settings(gemini_api_key="super-secret-value")
    assert isinstance(settings.gemini_api_key, SecretStr)
    assert settings.has_gemini_api_key is True
    assert settings.get_gemini_api_key() == "super-secret-value"
    assert "super-secret-value" not in repr(settings.gemini_api_key)
    assert "super-secret-value" not in repr(settings)
    assert "super-secret-value" not in str(settings.model_dump(mode="json"))


@pytest.mark.parametrize("value", [None, "", "   ", SecretStr(""), SecretStr("  ")])
def test_empty_gemini_api_key_means_not_configured(value) -> None:
    settings = Settings(gemini_api_key=value)
    assert settings.gemini_api_key is None
    assert settings.has_gemini_api_key is False
    assert settings.get_gemini_api_key() == ""


def test_gemini_api_key_loaded_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("GEMINI_API_KEY", "env-secret")
    settings = get_settings()
    assert isinstance(settings.gemini_api_key, SecretStr)
    assert settings.get_gemini_api_key() == "env-secret"


def test_missing_gemini_api_key_defaults_to_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    settings = get_settings()
    assert settings.gemini_api_key is None
    assert settings.has_gemini_api_key is False
    assert settings.llm_provider == "gemini"
    assert settings.llm_model


def test_llm_provider_and_model_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("LLM_PROVIDER", "Gemini")
    monkeypatch.setenv("LLM_MODEL", "models/gemini-test")
    settings = get_settings()
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "models/gemini-test"


def test_llm_timeout_and_retry_defaults() -> None:
    settings = Settings(database_url="sqlite://")
    assert settings.llm_timeout_seconds == 30.0
    assert settings.llm_max_attempts == 2
    assert settings.llm_retry_backoff_seconds == 1.0
    assert settings.llm_retry_max_backoff_seconds == 8.0
    # Default worst-case generation budget documented in .env.example.
    assert (
        settings.llm_timeout_seconds * settings.llm_max_attempts
        + settings.llm_retry_max_backoff_seconds
    ) == 68.0


def test_llm_timeout_and_retry_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("LLM_RETRY_BACKOFF_SECONDS", "0.25")
    monkeypatch.setenv("LLM_RETRY_MAX_BACKOFF_SECONDS", "4")
    settings = get_settings()
    assert settings.llm_timeout_seconds == 12.0
    assert settings.llm_max_attempts == 3
    assert settings.llm_retry_backoff_seconds == 0.25
    assert settings.llm_retry_max_backoff_seconds == 4.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"llm_timeout_seconds": 0},
        {"llm_timeout_seconds": -1},
        {"llm_timeout_seconds": float("nan")},
        {"llm_timeout_seconds": float("inf")},
        {"llm_max_attempts": 0},
        {"llm_max_attempts": 11},
        {"llm_retry_backoff_seconds": -0.1},
        {"llm_retry_backoff_seconds": float("nan")},
        {"llm_retry_max_backoff_seconds": -1},
        {"llm_retry_max_backoff_seconds": float("inf")},
    ],
)
def test_llm_timeout_and_retry_validation(kwargs) -> None:
    with pytest.raises(ValueError):
        Settings(database_url="sqlite://", **kwargs)


# -- .env resolution independent of the working directory --------------------


def test_resolve_env_file_is_repository_root_dotenv_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    resolved = resolve_env_file()
    assert resolved == _REPO_ROOT / ".env"
    assert resolved.name == ".env"
    assert resolved.parent == _REPO_ROOT


def test_get_settings_loads_repository_dotenv_from_any_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=postgresql+psycopg://user:pass@host/db\n"
        "GEMINI_API_KEY=file-secret\n"
        "LLM_PROVIDER=gemini\n"
        "LLM_MODEL=gemini-from-file\n"
        "CORS_ORIGINS=http://a.test,http://b.test\n"
        "DATA_DIR=/tmp/trail-data\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(app_config, "resolve_env_file", lambda: env_file)
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    settings = get_settings()
    assert settings.database_url == "postgresql+psycopg://user:pass@host/db"
    assert settings.get_gemini_api_key() == "file-secret"
    assert settings.llm_model == "gemini-from-file"
    assert settings.cors_origins == ["http://a.test", "http://b.test"]
    assert settings.data_dir == "/tmp/trail-data"
    assert "file-secret" not in repr(settings)


def test_settings_loads_explicit_env_file_from_any_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / "custom.env"
    env_file.write_text("GEMINI_API_KEY=custom-secret\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=env_file)
    assert settings.get_gemini_api_key() == "custom-secret"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://a.test", ["http://a.test"]),
        ("http://a.test, http://b.test", ["http://a.test", "http://b.test"]),
        ('["http://a.test", "http://b.test"]', ["http://a.test", "http://b.test"]),
        ("", []),
    ],
)
def test_cors_origins_parsing(raw: str, expected: list[str]) -> None:
    assert Settings(cors_origins=raw).cors_origins == expected


def test_ingestion_concurrency_is_restricted_to_one_thread() -> None:
    with pytest.raises(ValueError, match="INGESTION_CONCURRENCY must be 1"):
        Settings(ingestion_concurrency=2)


def test_root_env_example_lists_only_supported_variables() -> None:
    text = (_REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assigned = set(re.findall(r"^([A-Z][A-Z0-9_]*)\s*=", text, flags=re.MULTILINE))
    assert assigned == SUPPORTED_ENV_VARS
