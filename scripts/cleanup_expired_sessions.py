"""Manually delete research sessions inactive for >= SESSION_TTL_HOURS.

Cleanup also happens opportunistically on API traffic and at startup, so
this script is optional (e.g. for a cron job in deployments without steady
traffic). It refuses to touch production data unless DATABASE_URL is
configured, via the normal backend settings resolution.

Usage (repo root):  python scripts/cleanup_expired_sessions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parents[1] / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from app.config import get_settings
from app.db import create_engine_and_session_factory
from app.services.session_service import cleanup_expired_sessions


def main() -> int:
    settings = get_settings()
    engine, factory = create_engine_and_session_factory(settings.database_url)
    try:
        deleted = 0
        while True:
            batch = cleanup_expired_sessions(
                factory,
                ttl_hours=settings.session_ttl_hours,
                processing_stale_seconds=settings.processing_stale_seconds,
                limit=settings.session_cleanup_batch_size,
            )
            deleted += batch
            if batch == 0:
                break
    finally:
        engine.dispose()
    print(f"Deleted {deleted} expired research session(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
