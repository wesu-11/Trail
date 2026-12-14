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


def _lifespan(services: AppServices, engine):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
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
        lifespan=_lifespan(services, engine),
    )
    app.state.settings = settings
    app.state.services = services
    app.state.session_factory = session_factory
    app.state.engine = engine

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
