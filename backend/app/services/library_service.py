from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.config import Settings
from app.errors import BadRequestError, PaperNotFoundError, PaperProcessingError
from app.interfaces import (
    AppServices,
    IngestionError,
    IngestionRequest,
    IngestionResult,
    PipelineError,
)
from app.models import Chunk, Document, Paper
from app.schemas.library import (
    AddPaperResponse,
    DocumentInfo,
    PaperDetail,
    PaperListResponse,
    PaperSummary,
)

CHUNK_NAMESPACE = uuid.UUID("6f0f3e5c-2d4a-5b6e-8c9d-0a1b2c3d4e5f")


class IngestionDeadlineExceeded(Exception):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


def _as_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _run_with_deadline(fn, deadline_seconds: float):
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=deadline_seconds)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise IngestionDeadlineExceeded() from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


class LibraryService:
    def __init__(self, session: Session, services: AppServices, settings: Settings):
        self.session = session
        self.services = services
        self.settings = settings

    def add_paper(self, external_id: str) -> AddPaperResponse:
        cleaned = external_id.strip()
        if not cleaned:
            raise BadRequestError(
                "external_id must not be empty.", code="invalid_external_id"
            )

        paper = self.session.scalar(
            select(Paper)
            .where(Paper.source == "arxiv", Paper.external_id == cleaned)
            .with_for_update()
        )

        if paper is not None and paper.status == "ready":
            return self._build_add_response(paper, reused=True)

        if paper is not None and paper.status == "processing":
            started = _as_aware(paper.processing_started_at)
            stale = (
                started is None
                or (_now() - started).total_seconds()
                > self.settings.processing_stale_seconds
            )
            if not stale:
                raise PaperProcessingError(
                    details={
                        "paper_id": str(paper.id),
                        "status": paper.status,
                    }
                )

        discovered = None
        if paper is None or not paper.pdf_url or not paper.title:
            discovered = self.services.discovery.get_paper(cleaned)

        if paper is None:
            if discovered is None:
                raise PaperNotFoundError(details={"external_id": cleaned})
            paper = self._create_paper(discovered)
            self.session.add(paper)
            try:
                self.session.flush()
            except IntegrityError as exc:
                self.session.rollback()
                raise PaperProcessingError(
                    details={"external_id": cleaned, "status": "processing"}
                ) from exc
        elif discovered is not None:
            self._update_from_discovery(paper, discovered)

        paper.status = "processing"
        paper.error = None
        paper.processing_started_at = _now()
        self.session.commit()

        return self._process_paper(paper, discovered)

    def _create_paper(self, discovered) -> Paper:
        published = discovered.published
        return Paper(
            source=discovered.source or "arxiv",
            external_id=discovered.external_id,
            title=discovered.title,
            abstract=discovered.abstract,
            authors=list(discovered.authors),
            published_at=published,
            year=published.year if published else None,
            venue=discovered.venue,
            doi=discovered.doi,
            pdf_url=discovered.pdf_url,
            status="processing",
            index_version=self.settings.index_version,
        )

    def _update_from_discovery(self, paper: Paper, discovered) -> None:
        paper.title = discovered.title or paper.title
        paper.abstract = discovered.abstract or paper.abstract
        paper.authors = list(discovered.authors) or paper.authors
        paper.published_at = discovered.published or paper.published_at
        if discovered.published is not None:
            paper.year = discovered.published.year
        paper.venue = discovered.venue or paper.venue
        paper.doi = discovered.doi or paper.doi
        paper.pdf_url = discovered.pdf_url or paper.pdf_url

    def _process_paper(self, paper: Paper, discovered) -> AddPaperResponse:
        if not paper.pdf_url:
            return self._fail(
                paper,
                "No PDF URL available for this paper.",
                code="missing_pdf",
            )

        document_id = uuid.uuid4()
        request = IngestionRequest(
            paper_id=paper.id,
            document_id=document_id,
            external_id=paper.external_id,
            pdf_url=paper.pdf_url,
            title=paper.title,
            authors=list(paper.authors or []),
            data_dir=self.settings.data_dir,
            deadline_seconds=self.settings.ingestion_deadline_seconds,
        )

        started_at = time.perf_counter()
        try:
            result = _run_with_deadline(
                lambda: self.services.rag.ingestion.process(request),
                self.settings.ingestion_deadline_seconds,
            )
        except IngestionDeadlineExceeded:
            elapsed = int((time.perf_counter() - started_at) * 1000)
            return self._fail(
                paper,
                "Ingestion deadline exceeded.",
                code="ingestion_timeout",
                processing_time_ms=elapsed,
            )
        except IngestionError as exc:
            elapsed = int((time.perf_counter() - started_at) * 1000)
            return self._fail(
                paper,
                exc.message,
                code=exc.code,
                processing_time_ms=elapsed,
            )
        except PipelineError as exc:
            elapsed = int((time.perf_counter() - started_at) * 1000)
            return self._fail(
                paper,
                exc.message,
                code=exc.code,
                processing_time_ms=elapsed,
            )
        except Exception as exc:
            elapsed = int((time.perf_counter() - started_at) * 1000)
            return self._fail(
                paper,
                f"Ingestion failed: {exc}",
                code="ingestion_failed",
                processing_time_ms=elapsed,
            )

        elapsed = result.processing_time_ms
        if elapsed is None:
            elapsed = int((time.perf_counter() - started_at) * 1000)

        try:
            self._validate_result(result)
            self._persist_result(paper, request, result)
        except IngestionError as exc:
            return self._fail(
                paper,
                exc.message,
                code=exc.code,
                processing_time_ms=elapsed,
            )
        except Exception as exc:
            return self._fail(
                paper,
                f"Failed to store ingestion result: {exc}",
                code="persistence_failed",
                processing_time_ms=elapsed,
            )
        return self._build_add_response(paper, processing_time_ms=elapsed)

    def _validate_result(self, result: IngestionResult) -> None:
        if not result.chunks:
            raise IngestionError(
                "No extractable text found in PDF.",
                code="no_extractable_text",
            )
        if result.index_version != self.settings.index_version:
            raise IngestionError(
                "Ingestion index version does not match the configured version.",
                code="index_version_mismatch",
            )
        if result.embedding_dim != self.settings.embedding_dim:
            raise IngestionError(
                "Embedding dimension does not match the configured model.",
                code="embedding_dimension_mismatch",
            )
        for draft in result.chunks:
            if len(draft.embedding) != result.embedding_dim:
                raise IngestionError(
                    "A chunk embedding has the wrong dimension.",
                    code="embedding_dimension_mismatch",
                )

    def _persist_result(
        self,
        paper: Paper,
        request: IngestionRequest,
        result: IngestionResult,
    ) -> None:
        existing = self.session.scalar(
            select(Document).where(Document.paper_id == paper.id)
        )
        if existing is not None:
            self.session.delete(existing)
            self.session.flush()

        document = Document(
            id=request.document_id,
            paper_id=paper.id,
            storage_path=result.storage_path,
            content_hash=result.content_hash,
            page_count=result.page_count,
            references_json=result.references,
            status="extracted",
            extracted_at=_now(),
        )
        self.session.add(document)
        self.session.flush()

        for draft in result.chunks:
            chunk_id = uuid.uuid5(CHUNK_NAMESPACE, f"{document.id}:{draft.chunk_index}")
            self.session.add(
                Chunk(
                    id=chunk_id,
                    document_id=document.id,
                    paper_id=paper.id,
                    chunk_index=draft.chunk_index,
                    section_path=draft.section_path,
                    section_level=draft.section_level,
                    page_start=draft.page_start,
                    page_end=draft.page_end,
                    char_start=draft.char_start,
                    char_end=draft.char_end,
                    token_count=draft.token_count,
                    text=draft.text,
                    embedding=draft.embedding,
                    embedding_model=result.embedding_model,
                    embedding_revision=result.embedding_revision,
                    embedding_dim=result.embedding_dim,
                    embedding_normalized=result.embedding_normalized,
                    index_version=result.index_version,
                    chunking_version=result.chunking_version,
                    quality_flags=draft.quality_flags,
                    metadata_json=draft.metadata,
                )
            )

        paper.status = "ready"
        paper.error = None
        paper.index_version = result.index_version
        paper.processing_started_at = None
        self.session.commit()

    def _fail(
        self,
        paper: Paper,
        message: str,
        *,
        code: str,
        processing_time_ms: int | None = None,
    ) -> AddPaperResponse:
        self.session.rollback()
        stored = self.session.get(Paper, paper.id)
        if stored is None:
            raise PaperNotFoundError(details={"paper_id": str(paper.id)})
        document = self.session.scalar(
            select(Document).where(Document.paper_id == stored.id)
        )
        if document is not None:
            self.session.delete(document)
        stored.status = "failed"
        stored.error = f"{code}: {message}" if code else message
        stored.processing_started_at = None
        self.session.commit()
        return self._build_add_response(stored, processing_time_ms=processing_time_ms)

    def _build_add_response(
        self,
        paper: Paper,
        *,
        processing_time_ms: int | None = None,
        reused: bool | None = None,
    ) -> AddPaperResponse:
        document = self.session.scalar(
            select(Document).where(Document.paper_id == paper.id)
        )
        chunk_count = self.session.scalar(
            select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id)
        )
        references_count = len(document.references_json or []) if document else 0
        return AddPaperResponse(
            paper_id=paper.id,
            status=paper.status,
            document_id=document.id if document else None,
            chunk_count=int(chunk_count or 0),
            references_count=references_count,
            processing_time_ms=processing_time_ms,
            error=paper.error,
            reused=reused,
        )

    def list_papers(self, limit: int, offset: int) -> PaperListResponse:
        papers = (
            self.session.scalars(
                select(Paper)
                .options(selectinload(Paper.document))
                .order_by(Paper.added_at.desc(), Paper.created_at.desc())
                .offset(offset)
                .limit(limit)
            )
            .unique()
            .all()
        )
        items = []
        for paper in papers:
            chunk_count = self.session.scalar(
                select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id)
            )
            references_count = (
                len(paper.document.references_json or []) if paper.document else 0
            )
            items.append(
                PaperSummary(
                    paper_id=paper.id,
                    title=paper.title,
                    status=paper.status,
                    chunk_count=int(chunk_count or 0),
                    references_count=references_count,
                    added_at=paper.added_at,
                )
            )
        return PaperListResponse(items=items)

    def get_paper(self, paper_id: uuid.UUID) -> PaperDetail:
        paper = self.session.scalar(
            select(Paper)
            .options(selectinload(Paper.document))
            .where(Paper.id == paper_id)
        )
        if paper is None:
            raise PaperNotFoundError(details={"paper_id": str(paper_id)})
        chunk_count = self.session.scalar(
            select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id)
        )
        document = paper.document
        document_info = None
        references: list[Any] = []
        if document is not None:
            references = list(document.references_json or [])
            document_info = DocumentInfo(
                document_id=document.id,
                status=document.status,
                page_count=document.page_count,
                content_hash=document.content_hash,
                storage_path=document.storage_path,
                extracted_at=document.extracted_at,
                error=document.error,
            )
        return PaperDetail(
            paper_id=paper.id,
            external_id=paper.external_id,
            source=paper.source,
            title=paper.title,
            abstract=paper.abstract,
            authors=list(paper.authors or []),
            published_at=paper.published_at,
            year=paper.year,
            venue=paper.venue,
            doi=paper.doi,
            pdf_url=paper.pdf_url,
            status=paper.status,
            error=paper.error,
            index_version=paper.index_version,
            processing_started_at=paper.processing_started_at,
            added_at=paper.added_at,
            document=document_info,
            chunk_count=int(chunk_count or 0),
            references=references,
        )
