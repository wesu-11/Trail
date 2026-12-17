"""Paper-scoped semantic retrieval over stored chunk embeddings.

Production uses PostgreSQL + pgvector with the cosine-distance operator
``<=>``; the score exposed to callers is cosine similarity (``1 - distance``).
Unit tests run on SQLite where ``Vector384`` degrades to a JSON column, so a
pure-Python cosine fallback computes the same ranking.  Both paths apply the
same filters: the requested paper IDs and the paper's current index version.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from app.interfaces import RetrievalError, RetrievedChunk
from app.models import Chunk
from sqlalchemy import Float, bindparam, func, or_, select, text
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


# Table-fragment policy -------------------------------------------------------
#
# Header-less table continuation chunks (flagged ``table_fragment`` at
# ingestion) carry bare rows without their column headers or surrounding
# prose.  They are valuable evidence for table-related questions but must not
# crowd out prose evidence for ordinary questions.  Retrieval therefore
# fetches a wider pool and, for non-table questions, caps fragments to a
# small fill-in share; table-related questions keep pure score order.

_TABLE_POOL_FACTOR = 4
_TABLE_QUERY_TERMS = frozenset(
    {
        "acc",
        "accuracy",
        "benchmark",
        "benchmarks",
        "bleu",
        "compare",
        "compared",
        "comparison",
        "dataset",
        "datasets",
        "flops",
        "map",
        "parameters",
        "params",
        "performance",
        "result",
        "results",
        "score",
        "scores",
        "table",
        "tables",
        "throughput",
    }
)
_QUERY_TOKEN_RE = re.compile(r"[a-z0-9.]+")


def _is_table_query(question: str) -> bool:
    tokens = _QUERY_TOKEN_RE.findall(question.lower())
    if any(any(character.isdigit() for character in token) for token in tokens):
        return True
    return any(token in _TABLE_QUERY_TERMS for token in tokens)


def _is_table_fragment_chunk(chunk: RetrievedChunk) -> bool:
    flags = (chunk.metadata or {}).get("quality_flags") or {}
    return bool(flags.get("table_fragment"))


def _apply_table_policy(
    ranked: Sequence[RetrievedChunk], question: str, limit: int
) -> list[RetrievedChunk]:
    """Select top-``limit`` from a score-ranked pool under the fragment policy."""

    if limit <= 0 or not ranked:
        return []
    if _is_table_query(question):
        return list(ranked[:limit])
    plain = [chunk for chunk in ranked if not _is_table_fragment_chunk(chunk)]
    fragments = [chunk for chunk in ranked if _is_table_fragment_chunk(chunk)]
    selected = plain[:limit]
    if len(selected) < limit and fragments:
        cap = 1 if limit <= 3 else max(1, limit // 4)
        selected = selected + fragments[: min(cap, limit - len(selected))]
    return sorted(selected, key=lambda chunk: chunk.score, reverse=True)


def _to_retrieved(chunk: Any, score: float) -> RetrievedChunk:
    metadata = dict(chunk.metadata_json or {})
    # Surface chunk quality flags (e.g. table_fragment) to callers; stored
    # chunk rows carry them in their own column, not in metadata_json.
    quality_flags = getattr(chunk, "quality_flags", None)
    if quality_flags:
        metadata.setdefault("quality_flags", dict(quality_flags))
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
        metadata=metadata,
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
    # ``<=>`` returns a scalar distance.  The return type must be declared
    # explicitly: without it SQLAlchemy infers the embedding's vector type and
    # the driver tries to parse the float distance as a vector.
    distance = Chunk.embedding.op("<=>", return_type=Float)(query_vector)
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
        embed_started = time.perf_counter()
        vector = self._embed(question)
        embed_ms = int((time.perf_counter() - embed_started) * 1000)
        db_started = time.perf_counter()
        session = self.session_factory()
        try:
            dialect = session.get_bind().dialect.name
            self._reject_incompatible_index(session, ids, index_version)
            # Fetch a wider pool so the table-fragment policy can demote
            # header-less fragments without starving the result set.
            pool_limit = limit * _TABLE_POOL_FACTOR
            if dialect == "postgresql":
                ranked = self._postgres(session, ids, index_version, pool_limit, vector)
            else:
                ranked = self._python_cosine(
                    session, ids, index_version, pool_limit, vector
                )
            selected = _apply_table_policy(ranked, question, limit)
            # Stage split for Ask diagnostics: embedding vs database work.
            # The question text is never logged.
            logger.info(
                "retrieval_timing paper_id=%s embed_ms=%d db_ms=%d ranked=%d "
                "candidates=%d papers=%d",
                ids[0] if ids else "-",
                embed_ms,
                int((time.perf_counter() - db_started) * 1000),
                len(ranked),
                len(selected),
                len(ids),
            )
            return selected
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

    def _reject_incompatible_index(
        self,
        session: Session,
        paper_ids: list[uuid.UUID],
        index_version: str,
    ) -> None:
        """Fail loudly if stored chunks were built with another embedder.

        The index version usually encodes the embedding configuration, but it
        can be overridden.  Comparing the stored embedding metadata with the
        query embedder prevents comparing vectors from different spaces, which
        would silently produce meaningless rankings.
        """

        incompatible = session.scalar(
            select(func.count())
            .select_from(Chunk)
            .where(
                Chunk.paper_id.in_(paper_ids),
                Chunk.index_version == index_version,
                or_(
                    Chunk.embedding_model != self.embedder.model_name,
                    Chunk.embedding_revision != self.embedder.revision,
                    Chunk.embedding_dim != self.embedder.dimension,
                    Chunk.embedding_normalized != self.embedder.normalized,
                ),
            )
        )
        if incompatible:
            raise RetrievalError(
                "The stored index was built with a different embedding "
                "configuration; reprocess the paper.",
                code="index_incompatible",
                retryable=False,
                details={
                    "incompatible_chunks": int(incompatible),
                    "index_version": index_version,
                    "embedding_model": self.embedder.model_name,
                    "embedding_revision": self.embedder.revision,
                    "embedding_dim": self.embedder.dimension,
                    "embedding_normalized": self.embedder.normalized,
                },
            )

    def _postgres(
        self,
        session: Session,
        paper_ids: list[uuid.UUID],
        index_version: str,
        limit: int,
        vector: list[float],
    ) -> list[RetrievedChunk]:
        # The caller already widened ``limit`` for table policy. Keep SQL
        # output bounded to that pool; widen the HNSW graph search separately
        # because PostgreSQL applies paper/version filters after ANN scanning.
        candidate_limit = limit
        ef_search = max(100, candidate_limit * 10)

        # ef_search is supported by all pgvector HNSW versions. This setting
        # is local to this transaction and does not leak to other requests
        # using the pooled connection.
        session.execute(
            text("SELECT set_config('hnsw.ef_search', :ef_search, true)"),
            {"ef_search": str(ef_search)},
        )
        # pgvector 0.8+ continues the HNSW scan when SQL filters discard
        # candidates. Older versions ignore this custom setting and retain
        # the widened ef_search behavior above.
        session.execute(
            text("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
        )

        statement = build_postgres_statement(
            paper_ids, index_version, candidate_limit, vector
        )
        results: list[RetrievedChunk] = []
        for chunk, distance in session.execute(statement):
            # ``<=>`` is cosine distance; expose cosine similarity.
            results.append(_to_retrieved(chunk, 1.0 - float(distance)))

        # After filtering, truncate to the requested limit.
        return results[:limit]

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
