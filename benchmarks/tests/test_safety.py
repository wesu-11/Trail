"""Safety tests for the destructive benchmark suite."""

from __future__ import annotations

import pytest

from benchmarks.safety import (
    UnsafeDatabaseTarget,
    assert_destructive_target,
    classify_database_target,
)

LOCAL_URLS = [
    "postgresql+psycopg://trail@127.0.0.1:55432/trail_test",
    "postgresql+psycopg://trail@localhost/trail_test",
    "postgresql+psycopg://trail@[::1]:5432/trail_test",
    "postgresql+psycopg:///trail_test?host=/var/run/postgresql",
]

PRODUCTION_URLS = [
    "postgresql+psycopg://user:secret@aws-1-ap-south-1.pooler.supabase.com:5432/postgres",
    "postgresql+psycopg://user:secret@db.abcdefgh.supabase.co:5432/postgres",
    "postgresql+psycopg://user:secret@trail-production.up.railway.app:5432/trail",
    "postgresql+psycopg://user:secret@postgres.railway.internal:5432/trail",
]


@pytest.mark.parametrize("url", LOCAL_URLS)
def test_local_targets_are_destructible(url):
    target = assert_destructive_target(url)
    assert target.kind == "local"
    assert target.allowed


@pytest.mark.parametrize("url", PRODUCTION_URLS)
def test_production_hosts_are_always_refused(url):
    host = classify_database_target(url).host
    with pytest.raises(UnsafeDatabaseTarget, match="no override flag"):
        # Even the most permissive combination cannot unlock production.
        assert_destructive_target(url, allow_hosts=[host], confirmed=True)


def test_unknown_host_needs_explicit_allowlist_and_confirmation():
    url = "postgresql+psycopg://bench@staging-db.example.net:5432/trail_test"
    with pytest.raises(UnsafeDatabaseTarget, match="staging allowlist"):
        assert_destructive_target(url, confirmed=True)

    with pytest.raises(UnsafeDatabaseTarget, match="not explicitly confirmed"):
        assert_destructive_target(
            url, allow_hosts=["staging-db.example.net"], confirmed=False
        )

    target = assert_destructive_target(
        url, allow_hosts=["staging-db.example.net"], confirmed=True
    )
    assert target.allowed
    assert target.kind == "unknown"


def test_missing_or_unparseable_url_is_refused():
    with pytest.raises(UnsafeDatabaseTarget):
        assert_destructive_target("", confirmed=True)
    with pytest.raises(UnsafeDatabaseTarget):
        assert_destructive_target("not-a-url", confirmed=True)


def test_error_never_contains_credentials():
    secret = "super-secret-password"
    url = f"postgresql+psycopg://bench:{secret}@staging-db.example.net/trail"
    with pytest.raises(UnsafeDatabaseTarget) as excinfo:
        assert_destructive_target(url)
    assert secret not in str(excinfo.value)
    assert "bench" not in str(excinfo.value)


def test_cli_force_cannot_unlock_production(capsys):
    from benchmarks.run_benchmarks import main

    code = main(["--database-url", PRODUCTION_URLS[0], "--force"])

    assert code == 1
    assert "no override flag can permit this" in capsys.readouterr().out


def test_cli_force_cannot_unlock_unknown_host_without_allowlist(capsys):
    from benchmarks.run_benchmarks import main

    code = main(
        [
            "--database-url",
            "postgresql+psycopg://bench@staging-db.example.net/trail",
            "--force",
        ]
    )

    assert code == 1
    assert "staging allowlist" in capsys.readouterr().out


STAGING_URL = "postgresql+psycopg://bench@staging-db.example.net:5432/trail_test"
STAGING_HOST = "staging-db.example.net"


def test_cli_force_alone_is_rejected_for_allowlisted_staging_host(capsys):
    from benchmarks.run_benchmarks import main

    code = main(
        [
            "--database-url",
            STAGING_URL,
            "--allow-database-host",
            STAGING_HOST,
            "--force",
            "--check-target",
        ]
    )

    assert code == 1
    assert "not explicitly confirmed" in capsys.readouterr().out


def test_cli_confirm_destructive_succeeds_for_allowlisted_staging_host(capsys):
    from benchmarks.run_benchmarks import main

    code = main(
        [
            "--database-url",
            STAGING_URL,
            "--allow-database-host",
            STAGING_HOST,
            "--confirm-destructive",
            "--check-target",
        ]
    )

    assert code == 0
    assert STAGING_HOST in capsys.readouterr().out


def test_cli_production_stays_blocked_with_every_flag(capsys):
    from benchmarks.run_benchmarks import main

    code = main(
        [
            "--database-url",
            PRODUCTION_URLS[0],
            "--allow-database-host",
            "aws-1-ap-south-1.pooler.supabase.com",
            "--confirm-destructive",
            "--force",
            "--check-target",
        ]
    )

    assert code == 1
    assert "no override flag can permit this" in capsys.readouterr().out
