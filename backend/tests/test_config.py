from __future__ import annotations

import os
import pytest

from app.config import get_settings


def test_uses_database_url_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:pass@host/db")
    settings = get_settings()
    assert settings.database_url == "postgresql+psycopg://user:pass@host/db"


def test_fails_closed_when_no_database_url(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    # Ensure DATABASE_URL is not set
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="DATABASE_URL environment variable not set"):
        get_settings()


def test_allows_sqlite_in_test_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ALLOW_SQLITE", "true")
    settings = get_settings()
    assert settings.database_url == "sqlite://"


def test_refuses_sqlite_outside_test_environment(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    # Ensure ENVIRONMENT is not test
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("ALLOW_SQLITE", raising=False)
    with pytest.raises(RuntimeError, match="DATABASE_URL environment variable not set"):
        get_settings()


def test_respects_ENVIRONMENT_and_ALLOW_SQLITE(monkeypatch: pytest.MonkeyPatch) -> None:
    # Set ENVIRONMENT=production, ALLOW_SQLITE=false -> should raise
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ALLOW_SQLITE", "false")
    with pytest.raises(RuntimeError):
        get_settings()
