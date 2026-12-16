from __future__ import annotations

import uuid
from collections.abc import Generator

from fastapi import Request
from sqlalchemy.orm import Session

from app.config import Settings
from app.errors import AppError
from app.interfaces import AppServices


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_services(request: Request) -> AppServices:
    return request.app.state.services


def get_research_session_id(request: Request) -> uuid.UUID:
    """Current anonymous session id, set by ``SessionMiddleware``.

    Fail-closed: every session-scoped HTTP route requires the middleware
    to have established a session. A missing session is a server
    misconfiguration (500), never a silent downgrade to the shared
    NULL-session/legacy scope. Direct service calls in tests/tooling may
    still pass ``research_session_id=None`` explicitly for legacy rows;
    HTTP requests may not.
    """

    session_id = getattr(request.state, "research_session_id", None)
    if not isinstance(session_id, uuid.UUID):
        raise AppError(
            "Research session is not established for this request.",
            code="session_not_established",
            status_code=500,
        )
    return session_id


def get_db(request: Request) -> Generator[Session]:
    factory = request.app.state.session_factory
    session = factory()
    try:
        yield session
    finally:
        session.close()
