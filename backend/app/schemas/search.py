from __future__ import annotations

import uuid

from pydantic import BaseModel, Field, field_validator


class SearchRequest(BaseModel):
    paper_id: uuid.UUID
    query: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        return cleaned


class SearchResult(BaseModel):
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    title: str
    score: float
    text: str
    section_path: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
