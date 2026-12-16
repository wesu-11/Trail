from __future__ import annotations

import logging
import threading
import time
from functools import partial

from fastapi import Request
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.config import Settings
from app.services.library_service import INGESTION_REGISTRY
from app.services.session_service import (
    cleanup_expired_sessions,
    resolve_or_create_session,
)

logger = logging.getLogger("trail.sessions")

# Path segments (relative to the API prefix) whose handlers are
# session-scoped and therefore need a research session established.
# Public discovery deliberately mints no session: it is not scoped, and
# creating a database row per cookieless discovery request would be an
# unauthenticated growth vector. The frontend bootstrap establishes the
# session via the library endpoint on open.
_SESSION_SCOPED_SEGMENTS = ("library", "search", "ask", "answers")


class SessionMiddleware(BaseHTTPMiddleware):
    """Establish an anonymous research session on scoped API requests.

    Library, search, Ask and answer requests resolve the session cookie
    to a ``research_sessions`` row (creating a fresh, empty one when the
    cookie is missing, unknown, or expired) and expose it as
    ``request.state.research_session_id`` for the fail-closed route
    dependencies. New sessions are returned via a browser-session cookie
    (HttpOnly, no Max-Age/Expires) so refreshes and navigation keep the
    session while a fresh browser session starts empty. Health probes
    and public discovery never create sessions. Expired sessions are
    swept opportunistically — throttled per process by
    ``session_cleanup_interval_seconds`` behind a lock so concurrent
    requests never sweep twice at once — skipping any session with an
    active ingestion.
    """

    def __init__(self, app, *, session_factory, settings: Settings) -> None:
        super().__init__(app)
        self.session_factory = session_factory
        self.settings = settings
        # ``api_prefix`` may legitimately be "" (routes at the site root);
        # the middleware prefix must match the router mount exactly.
        self._prefix = settings.api_prefix.rstrip("/")
        self._scoped_prefixes = tuple(
            f"{self._prefix}/{segment}" for segment in _SESSION_SCOPED_SEGMENTS
        )
        self._excluded_paths = {
            f"{self._prefix}/health",
            f"{self._prefix}/health/rag",
            f"{self._prefix}/health/db",
        }
        self._cleanup_lock = threading.Lock()
        self._last_cleanup_at = float("-inf")

    @property
    def prefix(self) -> str:
        return self._prefix

    def should_establish_for_path(self, method: str, path: str) -> bool:
        if method.upper() == "OPTIONS":
            return False
        if path in self._excluded_paths:
            return False
        if path in {"/docs", "/redoc", "/openapi.json"}:
            return False
        return any(
            path == scoped or path.startswith(f"{scoped}/")
            for scoped in self._scoped_prefixes
        )

    def _should_establish(self, request: Request) -> bool:
        return self.should_establish_for_path(request.method, request.url.path)

    async def _maybe_cleanup(self, active_ids) -> None:
        settings = self.settings
        interval = settings.session_cleanup_interval_seconds
        if interval > 0 and time.monotonic() - self._last_cleanup_at < interval:
            return
        if not self._cleanup_lock.acquire(blocking=False):
            return
        try:
            # Another coroutine may have swept while we waited for the lock.
            if interval > 0 and time.monotonic() - self._last_cleanup_at < interval:
                return
            self._last_cleanup_at = time.monotonic()
            await run_in_threadpool(
                partial(
                    cleanup_expired_sessions,
                    self.session_factory,
                    ttl_hours=settings.session_ttl_hours,
                    processing_stale_seconds=settings.processing_stale_seconds,
                    active_paper_ids=active_ids,
                    limit=settings.session_cleanup_batch_size,
                )
            )
        except Exception:  # noqa: BLE001 - cleanup must never break a request
            logger.exception("Expired-session sweep failed")
        finally:
            self._cleanup_lock.release()

    async def dispatch(self, request: Request, call_next) -> Response:
        if not self._should_establish(request):
            return await call_next(request)

        settings = self.settings
        active_ids = INGESTION_REGISTRY.active_ids()
        await self._maybe_cleanup(active_ids)

        resolved = await run_in_threadpool(
            partial(
                resolve_or_create_session,
                self.session_factory,
                request.cookies.get(settings.session_cookie_name),
                ttl_hours=settings.session_ttl_hours,
                processing_stale_seconds=settings.processing_stale_seconds,
                active_paper_ids=active_ids,
            )
        )
        request.state.research_session_id = resolved.session_id

        response = await call_next(request)
        if resolved.new_token is not None:
            samesite = settings.session_cookie_samesite_effective
            secure = settings.session_cookie_secure_effective or samesite == "none"
            response.set_cookie(
                key=settings.session_cookie_name,
                value=resolved.new_token,
                path="/",
                httponly=True,
                secure=secure,
                samesite=samesite,
            )
        return response
