"""Shared fakes and fixtures for the RAG tests.

Kept separate from ``conftest.py`` so the ingestion test fixtures stay
untouched.  Everything here is deterministic and needs no network access.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from typing import Any

from app.interfaces import DiscoveryPaper, RetrievedChunk

DIMENSION = 384


def hashed_vector(text: str, dimension: int = DIMENSION) -> list[float]:
    """Deterministic, normalized pseudo-embedding for tests."""

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    vector = [digest[i % len(digest)] / 255.0 for i in range(dimension)]
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class HashingEmbedder:
    """Query embedder double sharing the ingestion ``Embedder`` surface."""

    model_name = "all-MiniLM-L6-v2"
    revision = "test-revision"
    dimension = DIMENSION
    normalized = True
    index_version = "test-index"
    max_tokens = 256

    def __init__(self, dimension: int = DIMENSION) -> None:
        self.dimension = dimension
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [hashed_vector(text, self.dimension) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return hashed_vector(text, self.dimension)


class FailingQueryEmbedder(HashingEmbedder):
    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("embedding backend exploded")


class FakeDiscovery:
    def __init__(self, papers: list[DiscoveryPaper] | None = None) -> None:
        self.papers = papers or []

    def search(self, query: str, limit: int, offset: int) -> list[DiscoveryPaper]:
        return self.papers[offset : offset + limit]

    def get_paper(self, external_id: str) -> DiscoveryPaper | None:
        for paper in self.papers:
            if paper.external_id == external_id:
                return paper
        return None


class StubIngestion:
    """Ingestion placeholder for service bundles that never ingest."""

    def process(self, request):  # pragma: no cover - not used in these tests
        raise AssertionError("ingestion must not run in retrieval/QA tests")


def make_chunk(
    *,
    chunk_id: uuid.UUID | None = None,
    paper_id: uuid.UUID | None = None,
    text: str = "The model used a dropout rate of 0.5.",
    score: float = 0.9,
    section_path: str | None = "3 Method",
    page_start: int | None = 4,
    page_end: int | None = 4,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id or uuid.uuid4(),
        paper_id=paper_id or uuid.uuid4(),
        text=text,
        score=score,
        section_path=section_path,
        page_start=page_start,
        page_end=page_end,
        char_start=0,
        char_end=len(text),
    )


def valid_output(
    chunk_id: uuid.UUID,
    *,
    answer: str = "The model used a dropout rate of 0.5.",
    quote: str = "dropout rate of 0.5",
) -> dict[str, Any]:
    return {
        "answer": answer,
        "claims": [{"text": answer, "chunk_id": str(chunk_id), "quote": quote}],
        "insufficient_evidence": False,
        "reason": None,
    }
