from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import JSONResponse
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
    IngestionJobInfo,
    PaperDetail,
    PaperListResponse,
)
from app.services.library_service import LibraryService

router = APIRouter(prefix="/library/papers", tags=["library"])
jobs_router = APIRouter(prefix="/library/jobs", tags=["library"])

_ERRORS = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    502: {"model": ErrorResponse},
    504: {"model": ErrorResponse},
}


def _service(
    request: Request, session, services, settings, session_id
) -> LibraryService:
    return LibraryService(
        session,
        services,
        settings,
        research_session_id=session_id,
        worker=getattr(request.app.state, "ingestion_worker", None),
    )


def _accepted(response: AddPaperResponse) -> Response:
    """202 for accepted background work, 200 for a reused ready paper."""

    status_code = 200 if (response.status == "ready" and response.reused) else 202
    return JSONResponse(
        status_code=status_code, content=response.model_dump(mode="json")
    )


@router.post(
    "",
    response_model=AddPaperResponse,
    status_code=202,
    responses={200: {"model": AddPaperResponse}, **_ERRORS},
)
def add_paper(
    payload: AddPaperRequest,
    request: Request,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> Response:
    service = _service(request, session, services, settings, research_session_id)
    return _accepted(service.add_paper(payload.external_id, force=payload.force))


@router.get("", response_model=PaperListResponse, responses=_ERRORS)
def list_papers(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> PaperListResponse:
    service = _service(request, session, services, settings, research_session_id)
    return service.list_papers(limit, offset)


@router.get(
    "/{paper_id}",
    response_model=PaperDetail,
    responses=_ERRORS,
)
def get_paper(
    paper_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> PaperDetail:
    service = _service(request, session, services, settings, research_session_id)
    return service.get_paper(paper_id)


@router.get(
    "/{paper_id}/job",
    response_model=IngestionJobInfo,
    responses=_ERRORS,
)
@router.get(
    "/{paper_id}/ingestion-job",
    response_model=IngestionJobInfo,
    responses=_ERRORS,
    include_in_schema=False,
)
def get_paper_job(
    paper_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> IngestionJobInfo:
    service = _service(request, session, services, settings, research_session_id)
    return service.get_paper_job(paper_id)


@router.post(
    "/{paper_id}/retry",
    response_model=AddPaperResponse,
    status_code=202,
    responses=_ERRORS,
)
@router.post(
    "/{paper_id}/retry-ingestion",
    response_model=AddPaperResponse,
    responses=_ERRORS,
    include_in_schema=False,
)
def retry_paper(
    paper_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> Response:
    service = _service(request, session, services, settings, research_session_id)
    return _accepted(service.retry_paper(paper_id))


@jobs_router.get(
    "/{job_id}",
    response_model=IngestionJobInfo,
    responses=_ERRORS,
)
def get_job(
    job_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> IngestionJobInfo:
    service = _service(request, session, services, settings, research_session_id)
    return service.get_job(job_id)


@router.delete(
    "/{paper_id}",
    status_code=204,
    responses=_ERRORS,
)
def delete_paper(
    paper_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> Response:
    service = _service(request, session, services, settings, research_session_id)
    service.delete_paper(paper_id)
    return Response(status_code=204)
