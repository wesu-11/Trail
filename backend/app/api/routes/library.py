from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from app.api.deps import (
    get_db,
    get_research_session_id,
    get_services,
    get_settings_dep,
)
from app.schemas.common import ErrorResponse
from app.schemas.library import (
    AddPaperRequest,
    AddPaperResponse,
    PaperDetail,
    PaperListResponse,
)
from app.services.library_service import LibraryService

router = APIRouter(prefix="/library/papers", tags=["library"])

_ERRORS = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    502: {"model": ErrorResponse},
    504: {"model": ErrorResponse},
}


@router.post(
    "",
    response_model=AddPaperResponse,
    responses=_ERRORS,
)
def add_paper(
    payload: AddPaperRequest,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> AddPaperResponse:
    service = LibraryService(
        session, services, settings, research_session_id=research_session_id
    )
    return service.add_paper(payload.external_id, force=payload.force)


@router.get("", response_model=PaperListResponse, responses=_ERRORS)
def list_papers(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> PaperListResponse:
    service = LibraryService(
        session, services, settings, research_session_id=research_session_id
    )
    return service.list_papers(limit, offset)


@router.get(
    "/{paper_id}",
    response_model=PaperDetail,
    responses=_ERRORS,
)
def get_paper(
    paper_id: uuid.UUID,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> PaperDetail:
    service = LibraryService(
        session, services, settings, research_session_id=research_session_id
    )
    return service.get_paper(paper_id)


@router.delete(
    "/{paper_id}",
    status_code=204,
    responses=_ERRORS,
)
def delete_paper(
    paper_id: uuid.UUID,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> Response:
    service = LibraryService(
        session, services, settings, research_session_id=research_session_id
    )
    service.delete_paper(paper_id)
    return Response(status_code=204)
