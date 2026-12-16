from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_research_session_id, get_services, get_settings_dep
from app.schemas.common import ErrorResponse
from app.schemas.search import SearchRequest, SearchResponse
from app.services.search_service import SearchService

router = APIRouter(tags=["search"])


@router.post(
    "/search",
    response_model=SearchResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
)
def search_paper(
    payload: SearchRequest,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> SearchResponse:
    service = SearchService(
        session, services, settings, research_session_id=research_session_id
    )
    return service.search(payload.paper_id, payload.query, payload.limit)
