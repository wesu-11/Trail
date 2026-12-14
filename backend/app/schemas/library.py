from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

PaperStatus = Literal["processing", "ready", "failed"]
TerminalPaperStatus = Literal["ready", "failed"]


class AddPaperRequest(BaseModel):
    external_id: str = Field(min_length=1)
    # Re-ingest the paper even if it is already ready (parser/config upgrade).
    force: bool = False

    @field_validator("external_id")
    @classmethod
    def strip_external_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("external_id must not be empty")
        return cleaned


class AddPaperResponse(BaseModel):
    paper_id: uuid.UUID
    status: TerminalPaperStatus
    document_id: uuid.UUID | None = None
    chunk_count: int = 0
    references_count: int = 0
    processing_time_ms: int | None = None
    error: str | None = None
    reused: bool | None = None


class PaperSummary(BaseModel):
    paper_id: uuid.UUID
    title: str
    status: PaperStatus
    chunk_count: int = 0
    references_count: int = 0
    added_at: datetime | None = None


class PaperListResponse(BaseModel):
    items: list[PaperSummary]


class DocumentInfo(BaseModel):
    document_id: uuid.UUID
    status: str
    page_count: int | None = None
    content_hash: str | None = None
    parser_name: str | None = None
    parser_version: str | None = None
    warnings: list[str] = []
    extracted_at: datetime | None = None
    error: str | None = None


class PaperDetail(BaseModel):
    paper_id: uuid.UUID
    external_id: str
    source: str
    title: str
    abstract: str | None = None
    authors: list[Any] = []
    published_at: date | None = None
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    pdf_url: str | None = None
    status: PaperStatus
    error: str | None = None
    index_version: str
    processing_started_at: datetime | None = None
    added_at: datetime | None = None
    document: DocumentInfo | None = None
    chunk_count: int = 0
    references: list[Any] = []
