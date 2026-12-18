"""Database-target safety for destructive benchmark runs.

The benchmark suite drops and recreates the schema of its target database, so
target validation is fail-closed:

* local/disposable hosts are allowed,
* known production/shared managed hosts are always refused -- no flag
  (including a generic ``--force``) can override this,
* any other non-local host must be explicitly allowlisted *and* explicitly
  confirmed as destructive.

The classifier only ever reports the host name, never credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

# Managed/shared platforms used by Trail or commonly confused with staging.
# A host matching any suffix is production for benchmark purposes.
PRODUCTION_HOST_SUFFIXES: tuple[str, ...] = (
    ".supabase.co",
    ".supabase.com",
    ".pooler.supabase.com",
    ".railway.app",
    ".railway.com",
    ".railway.internal",
    ".render.com",
    ".fly.io",
    ".fly.dev",
    ".neon.tech",
    ".rds.amazonaws.com",
    ".amazonaws.com",
    ".azure.com",
)

LOCAL_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}
)

TARGET_LOCAL = "local"
TARGET_PRODUCTION = "production"
TARGET_UNKNOWN = "unknown"


class UnsafeDatabaseTarget(RuntimeError):
    """The target database must not receive destructive benchmark operations."""


@dataclass(frozen=True, slots=True)
class DatabaseTarget:
    host: str
    kind: str
    allowed: bool
    reason: str


def _host_of(database_url: str) -> str:
    text = (database_url or "").strip()
    if not text:
        raise UnsafeDatabaseTarget("No database URL was provided; refusing.")
    try:
        parts = urlsplit(text)
        host = (parts.hostname or "").strip().lower().rstrip(".")
    except ValueError as exc:
        raise UnsafeDatabaseTarget(
            "The database URL is not parseable; refusing."
        ) from exc
    if host:
        return host
    # A local unix-socket URL has no hostname (e.g. ...?host=/var/run/postgresql
    # or postgresql+psycopg:///dbname).  Treat only that form as local.
    if "host=/" in text or text.split("://", 1)[-1].startswith("/"):
        return "localhost"
    raise UnsafeDatabaseTarget("The database URL has no host; refusing.")


def classify_database_target(database_url: str) -> DatabaseTarget:
    """Classify a URL's host without performing any connection."""

    host = _host_of(database_url)
    if host in LOCAL_HOSTS or host.endswith(".local"):
        return DatabaseTarget(host, TARGET_LOCAL, True, "local disposable host")
    for suffix in PRODUCTION_HOST_SUFFIXES:
        if host == suffix.lstrip(".") or host.endswith(suffix):
            return DatabaseTarget(
                host,
                TARGET_PRODUCTION,
                False,
                "matches a production/shared managed host suffix",
            )
    return DatabaseTarget(host, TARGET_UNKNOWN, False, "non-local host")


def assert_destructive_target(
    database_url: str,
    *,
    allow_hosts: tuple[str, ...] | list[str] = (),
    confirmed: bool = False,
) -> DatabaseTarget:
    """Return the target or raise before any destructive operation.

    ``confirmed`` is deliberately not sufficient by itself: a production host
    is refused first and an unknown host still needs the allowlist.
    """

    target = classify_database_target(database_url)
    if target.kind == TARGET_PRODUCTION:
        raise UnsafeDatabaseTarget(
            f"Refusing destructive benchmark operations on production/shared "
            f"host {target.host!r}: no override flag can permit this."
        )
    if target.kind == TARGET_LOCAL:
        return target
    allowed = {item.strip().lower().rstrip(".") for item in allow_hosts if item}
    if target.host not in allowed:
        raise UnsafeDatabaseTarget(
            f"Host {target.host!r} is not local and is not in the explicit "
            f"staging allowlist (--allow-database-host); refusing."
        )
    if not confirmed:
        raise UnsafeDatabaseTarget(
            f"Host {target.host!r} is allowlisted but destructive operations "
            f"were not explicitly confirmed (--confirm-destructive); refusing."
        )
    return DatabaseTarget(
        target.host, TARGET_UNKNOWN, True, "explicitly allowlisted staging host"
    )


__all__ = [
    "LOCAL_HOSTS",
    "PRODUCTION_HOST_SUFFIXES",
    "DatabaseTarget",
    "UnsafeDatabaseTarget",
    "assert_destructive_target",
    "classify_database_target",
]
