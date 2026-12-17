from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_research_session_id, get_services, get_settings_dep
from app.schemas.ask import AskRequest, AskResponse
from app.schemas.common import ErrorResponse
from app.services.qa_service import QAService

router = APIRouter(tags=["ask"])


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
def ask_paper(
    payload: AskRequest,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> AskResponse:
    service = QAService(
        session, services, settings, research_session_id=research_session_id
    )
    return service.ask(payload.paper_id, payload.question)
