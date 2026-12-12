from __future__ import annotations

from datetime import date

from pydantic import BaseModel


class DiscoveryPaperOut(BaseModel):
    external_id: str
    title: str
    authors: list[str] = []
    published: date | None = None
    abstract: str | None = None
    url: str
    pdf_url: str | None = None
    source: str = "arxiv"


class DiscoveryResponse(BaseModel):
    items: list[DiscoveryPaperOut]
