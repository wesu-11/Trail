from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator

VerificationStatus = Literal["verified", "partial", "insufficient", "failed"]


class AskRequest(BaseModel):
    paper_id: uuid.UUID
    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        return cleaned


class AskCitation(BaseModel):
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    title: str
    section_path: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    # Document-relative character offsets of the quote (None when the
    # chunk's document offset is unknown).  Never chunk-relative.
    char_start: int | None = None
    char_end: int | None = None
    quote: str
    support_status: Literal["verified", "unsupported"]


class AskResponse(BaseModel):
    answer_id: uuid.UUID
    answer: str
    insufficient_evidence: bool
    verification_status: VerificationStatus
    paper_id: uuid.UUID
    title: str
    citations: list[AskCitation]
    warnings: list[str] = []
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    embedding_model: str | None = None
    index_version: str | None = None
    chunking_version: str | None = None
    latency_ms: int | None = None
