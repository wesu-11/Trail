from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from app.config import Settings
from app.errors import (
    AppError,
    IndexVersionMismatchError,
    PaperNotFoundError,
    PaperNotReadyError,
    UnprocessableError,
    UpstreamError,
    UpstreamTimeoutError,
)
from app.interfaces import PipelineError, RetrievedChunk
from app.models import Paper
from app.schemas.search import SearchResponse, SearchResult


def assert_paper_searchable(
    session: Session,
    settings: Settings,
    paper_id: uuid.UUID,
    research_session_id: uuid.UUID | None = None,
) -> Paper:
    paper = session.get(Paper, paper_id)
    # Cross-session (or legacy NULL-session) papers are indistinguishable
    # from missing ones, so another session cannot probe or use them.
    # ``research_session_id=None`` is the direct-call/legacy scope.
    if paper is not None and paper.session_id != research_session_id:
        paper = None
    if paper is None:
        raise PaperNotFoundError(details={"paper_id": str(paper_id)})
    if paper.status != "ready":
        raise PaperNotReadyError(
            details={"paper_id": str(paper_id), "status": paper.status}
        )
    if paper.index_version != settings.index_version:
        raise IndexVersionMismatchError(
            details={
                "paper_id": str(paper_id),
                "paper_index_version": paper.index_version,
                "current_index_version": settings.index_version,
            }
        )
    return paper


def release_paper_snapshot(
    session: Session,
    paper: Paper,
    *,
    had_transaction: bool = False,
) -> None:
    """Detach a validated paper row and release its read transaction.

    ``session.get`` autobegins a transaction and checks out a pooled DB
    connection.  Long external work (embedding, retrieval, generation) must
    not hold that connection, so callers snapshot ``paper`` by expunging the
    fully loaded row before ending the read transaction.  The detached
    instance keeps the loaded column values needed for the rest of the
    request, and the next persistence transaction starts fresh.

    Never roll back a transaction that already existed before the paper load
    (``had_transaction=True``) or that contains unrelated pending session work
    (new/dirty/deleted rows or a nested transaction): doing so would silently
    discard the caller's changes.  In those cases only the snapshot is
    detached; normal request-scoped Ask/Search sessions have no pre-existing
    transaction or pending work, so their read transaction is still released.
    """

    session.expunge(paper)
    if had_transaction or not session.in_transaction():
        return
    if (
        session.in_nested_transaction()
        or session.new
        or session.dirty
        or session.deleted
    ):
        return
    session.rollback()


class SearchService:
    def __init__(
        self,
        session: Session,
        services,
        settings: Settings,
        research_session_id: uuid.UUID | None = None,
    ):
        self.session = session
        self.services = services
        self.settings = settings
        self.research_session_id = research_session_id

    def search(self, paper_id: uuid.UUID, query: str, limit: int) -> SearchResponse:
        had_transaction = self.session.in_transaction()
        paper = assert_paper_searchable(
            self.session, self.settings, paper_id, self.research_session_id
        )
        release_paper_snapshot(self.session, paper, had_transaction=had_transaction)
        try:
            chunks = self.services.rag.retriever.retrieve(
                query,
                [paper.id],
                limit,
                paper.index_version,
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc

        results = [self._to_result(chunk, paper.title) for chunk in chunks]
        return SearchResponse(query=query, results=results)

    def _upstream_error(self, exc: PipelineError) -> AppError:
        if exc.code == "index_incompatible":
            return UnprocessableError(exc.message, code=exc.code, details=exc.details)
        if exc.code == "embedding_input_too_long":
            return UnprocessableError(exc.message, code=exc.code, details=exc.details)
        if exc.code == "rate_limited":
            return AppError(
                exc.message,
                code=exc.code,
                status_code=429,
                details=exc.details,
            )
        if "timeout" in exc.code.lower():
            return UpstreamTimeoutError(exc.message, code=exc.code, details=exc.details)
        return UpstreamError(exc.message, code=exc.code, details=exc.details)

    def _to_result(self, chunk: RetrievedChunk, title: str) -> SearchResult:
        return SearchResult(
            chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            title=title,
            score=float(chunk.score),
            text=chunk.text,
            section_path=chunk.section_path,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
        )
