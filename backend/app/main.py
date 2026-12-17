from __future__ import annotations

import logging
import threading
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
from app.observability import RequestIdMiddleware, current_request_id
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


def _embedder_components(services: AppServices) -> list:
    """Unique embedder objects reachable from the RAG services, if any."""

    rag = getattr(services, "rag", None)
    found: list = []
    seen: set[int] = set()
    for component in (getattr(rag, "ingestion", None), getattr(rag, "retriever", None)):
        embedder = getattr(component, "embedder", None)
        if embedder is None or id(embedder) in seen:
            continue
        seen.add(id(embedder))
        found.append(embedder)
    return found


# Bounded wait for a warm-up thread at shutdown.  close() prevents any
# further initialization, so a thread still unwinding after this timeout
# is abandoned (daemon) rather than allowed to stall shutdown forever.
_WARMUP_JOIN_TIMEOUT_SECONDS = 30.0


def _run_warm_up(embedder) -> None:
    try:
        elapsed = embedder.warm_up()
    except Exception as exc:  # noqa: BLE001 - warm-up is best-effort, first use retries
        if getattr(exc, "code", None) == "embedding_closed":
            logger.info("Embedding warm-up cancelled by shutdown")
            return
        logger.exception(
            "Embedding model warm-up failed; it will be retried on first use"
        )
        return
    logger.info("Embedding model warm-up finished in %.2fs", elapsed)


def _lifespan(
    services: AppServices, engine, session_factory=None, settings=None, worker=None
):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Start the ingestion worker before the session sweep: its startup
        # pass reaps expired leases and fails orphan papers, and the sweep
        # then treats queued/running jobs as active ingestion.
        if worker is not None:
            try:
                worker.start()
            except Exception:  # noqa: BLE001 - jobs stay durable; poll loop retries
                logger.exception("Ingestion worker failed to start")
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
        # Warm the embedding model in a background thread: startup (and thus
        # readiness) never waits on a download or load, a failure is logged
        # and retried on first use, and the embedder's init lock guarantees
        # a racing first request shares the same single load.
        warmup_threads: list[threading.Thread] = []
        if settings is None or getattr(settings, "embedding_warm_up", True):
            for embedder in _embedder_components(services):
                if callable(getattr(embedder, "warm_up", None)):
                    thread = threading.Thread(
                        target=_run_warm_up,
                        args=(embedder,),
                        name="embedding-warmup",
                        daemon=True,
                    )
                    thread.start()
                    warmup_threads.append(thread)
        try:
            yield
        finally:
            # Drain/requeue in-flight ingestion before releasing the model:
            # the worker shares the process embedder, and its leases must be
            # returned to the queue rather than failed by shutdown.
            if worker is not None:
                try:
                    worker.stop()
                except Exception:  # noqa: BLE001 - shutdown must continue
                    logger.exception("Failed to stop the ingestion worker")
            # Close pooled HTTP clients and release the engine's connections.
            close = getattr(services.discovery, "close", None)
            if callable(close):
                close()
            # The Gemini provider owns a shared pooled HTTP client; close it
            # like discovery's.  Generators without a client (mocks/fakes)
            # simply have no ``close``.
            generator_close = getattr(
                getattr(getattr(services, "rag", None), "generator", None),
                "close",
                None,
            )
            if callable(generator_close):
                try:
                    generator_close()
                except Exception:  # noqa: BLE001 - shutdown is best-effort
                    logger.exception("Failed to close the generator HTTP client")
            # Order matters: close() first marks each embedder closed
            # without waiting for any in-progress load (separate lifecycle
            # lock), so no warm-up thread can initialize or publish a model
            # after this point.  Joining afterwards is bounded: it only
            # waits for a thread unwinding into the closed state or
            # finishing an encode that started before close.
            for embedder in _embedder_components(services):
                release = getattr(embedder, "close", None)
                if callable(release):
                    try:
                        release()
                    except Exception:  # noqa: BLE001 - shutdown is best-effort
                        logger.exception("Failed to release the embedding model")
            for thread in warmup_threads:
                thread.join(timeout=_WARMUP_JOIN_TIMEOUT_SECONDS)
                if thread.is_alive():
                    logger.warning(
                        "Embedding warm-up thread still running after shutdown "
                        "timeout; the closed embedder prevents any further "
                        "model initialization from it"
                    )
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

    # One process-wide ingestion worker per engine (shared with direct
    # LibraryService calls).  Created here but started by the lifespan;
    # enqueue also wakes it lazily for embedders that never run lifespan
    # (e.g. a bare TestClient).
    from app.services.ingestion_worker import get_or_create_worker

    ingestion_worker = get_or_create_worker(session_factory, services, settings)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Trail research intelligence backend API.",
        lifespan=_lifespan(
            services, engine, session_factory, settings, worker=ingestion_worker
        ),
    )
    app.state.settings = settings
    app.state.services = services
    app.state.session_factory = session_factory
    app.state.engine = engine
    app.state.ingestion_worker = ingestion_worker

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

    # Added last => outermost, so every request (including CORS preflights)
    # gets one correlation id and one timed access line.
    app.add_middleware(RequestIdMiddleware, api_prefix=settings.api_prefix)

    for router in (
        health.router,
        discovery.router,
        library.router,
        library.jobs_router,
        search.router,
        ask.router,
        answers.router,
    ):
        app.include_router(router, prefix=settings.api_prefix)

    _assert_session_coverage(app, settings)

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        # One correlated line per failed request: code/status/route only --
        # never the message details, question text or provider body.
        route = request.scope.get("route")
        logger.log(
            logging.ERROR if exc.status_code >= 500 else logging.WARNING,
            "app_error request_id=%s code=%s status=%s route=%s",
            current_request_id(),
            exc.code,
            exc.status_code,
            getattr(route, "path", None) or request.url.path,
        )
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
