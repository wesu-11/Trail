from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import answers, ask, discovery, health, library, search
from app.api.session_middleware import SessionMiddleware
from app.config import Settings, get_settings
from app.db import create_engine_and_session_factory
from app.errors import AppError, error_body
from app.interfaces import AppServices
from app.providers import build_app_services

logger = logging.getLogger("trail")

EXCEPTION_RESPONSES = {
    400: {"description": "Malformed request"},
    404: {"description": "Resource not found"},
    409: {"description": "Conflict or processing state"},
    422: {"description": "Invalid state"},
    429: {"description": "Rate limited"},
    500: {"description": "Unexpected server error"},
    502: {"description": "Upstream failure"},
    503: {"description": "Service unavailable"},
    504: {"description": "Upstream timeout"},
}


def _lifespan(services: AppServices, engine, session_factory=None, settings=None):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if session_factory is not None:
            try:
                from app.services.session_service import cleanup_expired_sessions

                cleanup_expired_sessions(
                    session_factory,
                    ttl_hours=(settings.session_ttl_hours if settings else 24.0),
                    processing_stale_seconds=(
                        settings.processing_stale_seconds if settings else 600.0
                    ),
                    limit=(settings.session_cleanup_batch_size if settings else 100),
                )
            except Exception:  # noqa: BLE001 - startup sweep is best-effort
                logger.exception("Startup expired-session sweep failed")
        try:
            yield
        finally:
            # Close pooled HTTP clients and release the engine's connections.
            close = getattr(services.discovery, "close", None)
            if callable(close):
                close()
            if engine is not None:
                engine.dispose()

    return lifespan


_SESSION_SCOPED_TAGS = {"library", "search", "ask", "answers"}


def _assert_session_coverage(app: FastAPI, settings: Settings) -> None:
    """Fail startup if any session-scoped route could miss the middleware.

    The session middleware only establishes sessions under the configured
    API prefix. If a scoped router were ever mounted elsewhere (or the
    middleware dropped), requests would reach the fail-closed dependencies
    without a session and every scoped call would 500 — preferable to a
    silent shared-library fallback, and better caught at startup.
    """

    if not any(entry.cls is SessionMiddleware for entry in app.user_middleware):
        raise RuntimeError("SessionMiddleware is not mounted on the application.")
    prefix = settings.api_prefix.rstrip("/")
    for route in app.routes:
        tags = set(getattr(route, "tags", []) or [])
        if not tags & _SESSION_SCOPED_TAGS:
            continue
        path = getattr(route, "path", "") or ""
        if prefix and not path.startswith(f"{prefix}/"):
            raise RuntimeError(
                f"Session-scoped route {path!r} is mounted outside the API "
                f"prefix {prefix!r}; SessionMiddleware would not establish "
                "a research session for it."
            )


def create_app(
    *,
    settings: Settings | None = None,
    services: AppServices | None = None,
    session_factory=None,
) -> FastAPI:
    settings = settings or get_settings()
    services = services or build_app_services(settings)

    engine = None
    if session_factory is None:
        engine, session_factory = create_engine_and_session_factory(
            settings.database_url
        )

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Trail research intelligence backend API.",
        lifespan=_lifespan(services, engine, session_factory, settings),
    )
    app.state.settings = settings
    app.state.services = services
    app.state.session_factory = session_factory
    app.state.engine = engine

    # Session middleware is added first so CORS (added next) wraps it:
    # preflight requests never create sessions, while credentialed actual
    # responses still receive the session cookie.
    app.add_middleware(
        SessionMiddleware,
        session_factory=session_factory,
        settings=settings,
    )

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    for router in (
        health.router,
        discovery.router,
        library.router,
        search.router,
        ask.router,
        answers.router,
    ):
        app.include_router(router, prefix=settings.api_prefix)

    _assert_session_coverage(app, settings)

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc.code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=error_body(
                "invalid_request",
                "Request validation failed.",
                {"errors": jsonable_encoder(exc.errors())},
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(code, str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error while processing %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content=error_body("internal_error", "An unexpected error occurred."),
        )

    return app


app = create_app()
