from __future__ import annotations

from fastapi import APIRouter, Depends, Response
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_services
from app.providers import service_availability
from app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/health/rag", response_model=HealthResponse)
def health_rag(
    response: Response,
    services=Depends(get_services),
) -> HealthResponse:
    availability = service_availability(services)
    if "unavailable" in availability.values():
        response.status_code = 503
        return HealthResponse(status="degraded", services=availability)
    return HealthResponse(status="ok", services=availability)


@router.get("/health/db", response_model=HealthResponse)
def health_db(session: Session = Depends(get_db)) -> HealthResponse:
    session.execute(text("SELECT 1"))
    return HealthResponse(status="ok")
