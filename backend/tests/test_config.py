from __future__ import annotations

from collections.abc import Iterator

import pytest

from app.config import get_settings
from app.db import create_engine_and_session_factory


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    get_settings.cache_clear()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("ALLOW_SQLITE", raising=False)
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
