from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Response
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_services
from app.providers import service_availability
from app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])
logger = logging.getLogger("trail.health")


def _pool_services(session: Session) -> dict[str, str]:
    """Connection-pool utilization of the request's engine (best effort)."""

    bind = session.get_bind()
    engine = getattr(bind, "engine", bind)
    pool = getattr(engine, "pool", None)
    services: dict[str, str] = {}
    for name in ("checkedout", "size", "overflow"):
        method = getattr(pool, name, None)
        if not callable(method):
            continue
        try:
            services[f"pool_{name}"] = str(method())
        except Exception:  # noqa: BLE001,S110 - dialect-dependent stats
            continue
    return services


def _embedding_services(services: Any) -> dict[str, str]:
    """Embedding model state without triggering a load."""

    rag = getattr(services, "rag", None)
    result: dict[str, str] = {}
    seen: set[int] = set()
    for component in (
        getattr(rag, "retriever", None),
        getattr(rag, "ingestion", None),
    ):
        embedder = getattr(component, "embedder", None)
        if embedder is None or id(embedder) in seen:
            continue
        seen.add(id(embedder))
        state = getattr(embedder, "load_state", None)
        if not callable(state):
            continue
        try:
            data = state()
        except Exception:  # noqa: BLE001 - health must never fail on stats
            continue
        result["embedding_loaded"] = str(bool(data.get("loaded"))).lower()
        result["embedding_load_count"] = str(data.get("load_count", 0))
    return result


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/health/rag", response_model=HealthResponse)
def health_rag(
    response: Response,
    services=Depends(get_services),
) -> HealthResponse:
    availability = service_availability(services)
    availability.update(_embedding_services(services))
    if "unavailable" in availability.values():
        response.status_code = 503
        return HealthResponse(status="degraded", services=availability)
    return HealthResponse(status="ok", services=availability)


@router.get("/health/db", response_model=HealthResponse)
def health_db(session: Session = Depends(get_db)) -> HealthResponse:
    session.execute(text("SELECT 1"))
    return HealthResponse(status="ok", services=_pool_services(session) or None)
