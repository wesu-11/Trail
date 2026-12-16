from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_research_session_id, get_services, get_settings_dep
from app.schemas.ask import AskResponse
from app.schemas.common import ErrorResponse
from app.services.qa_service import QAService

router = APIRouter(prefix="/answers", tags=["answers"])


@router.get(
    "/{answer_id}",
    response_model=AskResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_answer(
    answer_id: uuid.UUID,
    session: Session = Depends(get_db),
    services=Depends(get_services),
    settings=Depends(get_settings_dep),
    research_session_id: uuid.UUID = Depends(get_research_session_id),
) -> AskResponse:
    service = QAService(
        session, services, settings, research_session_id=research_session_id
    )
    return service.get_answer(answer_id)
