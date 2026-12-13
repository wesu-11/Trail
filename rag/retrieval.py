"""Paper-scoped semantic retrieval over stored chunk embeddings.

Production uses PostgreSQL + pgvector with the cosine-distance operator
``<=>``; the score exposed to callers is cosine similarity (``1 - distance``).
Unit tests run on SQLite where ``Vector384`` degrades to a JSON column, so a
pure-Python cosine fallback computes the same ranking.  Both paths apply the
same filters: the requested paper IDs and the paper's current index version.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from app.interfaces import RetrievalError, RetrievedChunk
from app.models import Chunk
from sqlalchemy import bindparam, select
from sqlalchemy.orm import Session

logger = logging.getLogger("trail.rag.retrieval")

SessionFactory = Callable[[], Session]


class QueryEmbedder(Protocol):
    model_name: str
    revision: str
    dimension: int
    normalized: bool

    def embed_query(self, text: str) -> list[float]: ...


def _coerce_ids(paper_ids: Sequence[uuid.UUID | str]) -> list[uuid.UUID]:
    return [
        item if isinstance(item, uuid.UUID) else uuid.UUID(str(item))
        for item in paper_ids
    ]


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sum(value * value for value in left) ** 0.5
    right_norm = sum(value * value for value in right) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _to_retrieved(chunk: Any, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk.id,
        paper_id=chunk.paper_id,
        text=chunk.text,
        score=float(score),
        section_path=chunk.section_path,
        section_level=chunk.section_level,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        token_count=chunk.token_count,
        metadata=dict(chunk.metadata_json or {}),
    )


def build_postgres_statement(
    paper_ids: Sequence[uuid.UUID],
    index_version: str,
    limit: int,
    vector: Sequence[float],
):
    """Build the pgvector similarity statement.

    Exposed separately so the SQL shape (cosine operator + filters) can be
    compiled and asserted in tests without a live PostgreSQL server.
    """

    query_vector = bindparam(
        "query_vector",
        value=list(vector),
        type_=Chunk.embedding.type,
    )
    distance = Chunk.embedding.op("<=>")(query_vector)
    return (
        select(Chunk, distance.label("distance"))
        .where(
            Chunk.paper_id.in_(paper_ids),
            Chunk.index_version == index_version,
        )
        .order_by(distance)
        .limit(limit)
    )


class PgVectorRetriever:
    """Retriever backed by pgvector (PostgreSQL) or cosine fallback (SQLite)."""

    def __init__(
        self,
        embedder: QueryEmbedder,
        session_factory: SessionFactory,
    ) -> None:
        self.embedder = embedder
        self.session_factory = session_factory

    def retrieve(
        self,
        question: str,
        paper_ids: list[uuid.UUID],
        limit: int,
        index_version: str,
    ) -> list[RetrievedChunk]:
        ids = _coerce_ids(paper_ids)
        if not ids or limit <= 0:
            return []
        if not index_version:
            raise RetrievalError(
                "An index version is required for retrieval.",
                code="missing_index_version",
                retryable=False,
            )
        vector = self._embed(question)
        session = self.session_factory()
        try:
            dialect = session.get_bind().dialect.name
            if dialect == "postgresql":
                return self._postgres(session, ids, index_version, limit, vector)
            return self._python_cosine(session, ids, index_version, limit, vector)
        except RetrievalError:
            raise
        except Exception as exc:  # noqa: BLE001 - database errors become retrieval errors
            raise RetrievalError(
                "Retrieval failed.",
                code="retrieval_failed",
                retryable=False,
                details={"cause": type(exc).__name__},
            ) from exc
        finally:
            session.close()

    def _embed(self, question: str) -> list[float]:
        try:
            return self.embedder.embed_query(question)
        except RetrievalError:
            raise
        except Exception as exc:  # noqa: BLE001 - embedding providers are opaque
            raise RetrievalError(
                "Embedding the question failed.",
                code="query_embedding_failed",
                retryable=False,
                details={"cause": type(exc).__name__},
            ) from exc

    def _postgres(
        self,
        session: Session,
        paper_ids: list[uuid.UUID],
        index_version: str,
        limit: int,
        vector: list[float],
    ) -> list[RetrievedChunk]:
        statement = build_postgres_statement(paper_ids, index_version, limit, vector)
        results: list[RetrievedChunk] = []
        for chunk, distance in session.execute(statement):
            # ``<=>`` is cosine distance; expose cosine similarity.
            results.append(_to_retrieved(chunk, 1.0 - float(distance)))
        return results

    def _python_cosine(
        self,
        session: Session,
        paper_ids: list[uuid.UUID],
        index_version: str,
        limit: int,
        vector: list[float],
    ) -> list[RetrievedChunk]:
        chunks = session.scalars(
            select(Chunk).where(
                Chunk.paper_id.in_(paper_ids),
                Chunk.index_version == index_version,
            )
        ).all()
        scored = [
            (chunk, _cosine_similarity(vector, list(chunk.embedding or [])))
            for chunk in chunks
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [_to_retrieved(chunk, score) for chunk, score in scored[:limit]]


__all__ = [
    "PgVectorRetriever",
    "QueryEmbedder",
    "SessionFactory",
    "build_postgres_statement",
]
