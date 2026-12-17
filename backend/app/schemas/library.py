from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

PaperStatus = Literal["queued", "processing", "ready", "failed"]
TerminalPaperStatus = Literal["ready", "failed"]
# Job lifecycle as exposed to clients.  ``succeeded``/``cancelled`` are
# terminal row states; the paper status carries the user-visible outcome.
IngestionJobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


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


class IngestionJobInfo(BaseModel):
    """Latest ingestion job for a paper (also the job-status response)."""

    job_id: uuid.UUID
    paper_id: uuid.UUID
    status: IngestionJobStatus
    attempts: int = 0
    max_attempts: int = 3
    force: bool = False
    enqueued_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    run_after: datetime | None = None
    last_error_code: str | None = None
    last_error: str | None = None
    processing_time_ms: int | None = None


class AddPaperResponse(BaseModel):
    paper_id: uuid.UUID
    # ``queued``/``processing`` mean the job was accepted and ingestion is
    # running in the background (HTTP 202); poll the paper or job endpoint
    # for the terminal ``ready``/``failed`` state.  A reused ready paper is
    # returned synchronously with HTTP 200.
    status: PaperStatus
    job_id: uuid.UUID | None = None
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
    updated_at: datetime | None = None
    document: DocumentInfo | None = None
    chunk_count: int = 0
    references: list[Any] = []
    # Latest ingestion job for this paper, when one exists.
    job: IngestionJobInfo | None = None
