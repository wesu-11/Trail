from __future__ import annotations

import threading
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.config import Settings
from app.discovery import normalize_external_id
from app.errors import (
    AppError,
    BadRequestError,
    PaperNotFoundError,
    PaperProcessingError,
    UpstreamTimeoutError,
)
from app.interfaces import (
    AppServices,
    IngestionError,
    IngestionRequest,
    IngestionResult,
    PipelineError,
)
from app.models import Answer, Chunk, Document, Paper, Query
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


class IngestionRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[uuid.UUID, threading.Event] = {}

    def try_begin(self, paper_id: uuid.UUID) -> threading.Event | None:
        with self._lock:
            if paper_id in self._active:
                return None
            event = threading.Event()
            self._active[paper_id] = event
            return event

    def end(self, paper_id: uuid.UUID) -> None:
        with self._lock:
            self._active.pop(paper_id, None)

    def is_active(self, paper_id: uuid.UUID) -> bool:
        with self._lock:
            return paper_id in self._active

    def cancel(self, paper_id: uuid.UUID) -> None:
        with self._lock:
            event = self._active.get(paper_id)
        if event is not None:
            event.set()

    def wait_until_idle(self, paper_id: uuid.UUID, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.is_active(paper_id):
                return True
            time.sleep(0.01)
        return not self.is_active(paper_id)

    def clear(self) -> None:
        with self._lock:
            self._active.clear()


INGESTION_REGISTRY = IngestionRegistry()


def _now() -> datetime:
    return datetime.now(UTC)


def _as_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _run_with_deadline(
    fn,
    deadline_seconds: float,
    *,
    cancel_event: threading.Event,
    on_finished,
):
    outcome: dict[str, Any] = {}
    finished = threading.Event()

    def runner() -> None:
        try:
            outcome["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc
        finally:
            finished.set()
            on_finished()

    thread = threading.Thread(
        target=runner,
        name="ingestion-worker",
        daemon=True,
    )
    thread.start()
    if not finished.wait(deadline_seconds):
        cancel_event.set()
        raise IngestionDeadlineExceeded()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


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
        normalized_id = normalize_external_id(cleaned)
        if not normalized_id:
            raise BadRequestError(
                "external_id must contain a valid arXiv identifier.",
                code="invalid_external_id",
            )

        paper = self.session.scalar(
            select(Paper)
            .where(Paper.source == "arxiv", Paper.external_id == normalized_id)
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

        if paper is not None and INGESTION_REGISTRY.is_active(paper.id):
            raise PaperProcessingError(
                details={
                    "paper_id": str(paper.id),
                    "status": "processing",
                    "reason": "ingestion_worker_still_running",
                }
            )

        discovered = None
        if paper is None or not paper.pdf_url or not paper.title:
            discovered = self.services.discovery.get_paper(normalized_id)

        if paper is None:
            if discovered is None:
                raise PaperNotFoundError(details={"external_id": normalized_id})
            paper = self._create_paper(discovered)
            self.session.add(paper)
            try:
                self.session.flush()
            except IntegrityError as exc:
                self.session.rollback()
                raise PaperProcessingError(
                    details={"external_id": normalized_id, "status": "processing"}
                ) from exc
        elif discovered is not None:
            self._update_from_discovery(paper, discovered)

        cancel_event = INGESTION_REGISTRY.try_begin(paper.id)
        if cancel_event is None:
            self.session.rollback()
            raise PaperProcessingError(
                details={
                    "paper_id": str(paper.id),
                    "status": "processing",
                    "reason": "ingestion_worker_still_running",
                }
            )

        try:
            paper.status = "processing"
            paper.error = None
            paper.processing_started_at = _now()
            self.session.commit()
        except Exception:
            INGESTION_REGISTRY.end(paper.id)
            raise

        return self._process_paper(paper, cancel_event)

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

    def _process_paper(
        self,
        paper: Paper,
        cancel_event: threading.Event,
    ) -> AddPaperResponse:
        if not paper.pdf_url:
            INGESTION_REGISTRY.end(paper.id)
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
            cancel_event=cancel_event,
        )

        started_at = time.perf_counter()
        try:
            result = _run_with_deadline(
                lambda: self.services.rag.ingestion.process(request),
                self.settings.ingestion_deadline_seconds,
                cancel_event=cancel_event,
                on_finished=lambda: INGESTION_REGISTRY.end(paper.id),
            )
        except IngestionDeadlineExceeded:
            INGESTION_REGISTRY.cancel(paper.id)
            elapsed = int((time.perf_counter() - started_at) * 1000)
            self._fail(
                paper,
                "Ingestion deadline exceeded.",
                code="ingestion_timeout",
                processing_time_ms=elapsed,
            )
            raise UpstreamTimeoutError(
                "Ingestion deadline exceeded.",
                code="ingestion_timeout",
                details={"paper_id": str(paper.id)},
            ) from None
        except AppError as exc:
            elapsed = int((time.perf_counter() - started_at) * 1000)
            self._fail(
                paper,
                exc.message,
                code=exc.code,
                processing_time_ms=elapsed,
            )
            raise
        except PipelineError as exc:
            elapsed = int((time.perf_counter() - started_at) * 1000)
            response = self._fail(
                paper,
                exc.message,
                code=exc.code,
                processing_time_ms=elapsed,
            )
            if "timeout" in exc.code.lower():
                raise UpstreamTimeoutError(
                    exc.message,
                    code=exc.code,
                    details=exc.details,
                ) from exc
            return response
        except Exception as exc:
            elapsed = int((time.perf_counter() - started_at) * 1000)
            self._fail(
                paper,
                "Ingestion failed unexpectedly.",
                code="internal_error",
                processing_time_ms=elapsed,
            )
            raise AppError(
                "Ingestion failed unexpectedly.",
                code="internal_error",
                status_code=500,
            ) from exc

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
            self._fail(
                paper,
                "Failed to store ingestion result.",
                code="persistence_failed",
                processing_time_ms=elapsed,
            )
            raise AppError(
                "Failed to store ingestion result.",
                code="persistence_failed",
                status_code=500,
            ) from exc
        return self._build_add_response(paper, processing_time_ms=elapsed)

    def _validate_result(self, result: IngestionResult) -> None:
        if not result.chunks:
            raise IngestionError(
                "No extractable text found in PDF.",
                code="no_extractable_text",
            )
        checks = (
            (
                result.index_version,
                self.settings.index_version,
                "index_version_mismatch",
                "index version",
            ),
            (
                result.embedding_model,
                self.settings.embedding_model,
                "embedding_model_mismatch",
                "embedding model",
            ),
            (
                result.embedding_revision,
                self.settings.embedding_revision,
                "embedding_revision_mismatch",
                "embedding revision",
            ),
            (
                result.embedding_dim,
                self.settings.embedding_dim,
                "embedding_dimension_mismatch",
                "embedding dimension",
            ),
            (
                result.embedding_normalized,
                self.settings.embedding_normalized,
                "embedding_normalization_mismatch",
                "embedding normalization",
            ),
            (
                result.chunking_version,
                self.settings.chunking_version,
                "chunking_version_mismatch",
                "chunking version",
            ),
        )
        for actual, expected, code, label in checks:
            if actual != expected:
                raise IngestionError(
                    f"Ingestion {label} does not match the configured value.",
                    code=code,
                    details={"expected": expected, "actual": actual},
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
        self._invalidate_stale_answers(paper.id)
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

    def _invalidate_stale_answers(self, paper_id: uuid.UUID) -> None:
        answers = self.session.scalars(
            select(Answer)
            .join(Query, Answer.query_id == Query.id)
            .where(Query.paper_id == paper_id)
        ).all()
        for answer in answers:
            if answer.verification_status not in {"verified", "partial"}:
                continue
            payload = dict(answer.answer_json or {})
            payload["stale"] = True
            payload["stale_reason"] = "paper_reprocessed"
            payload["previous_verification_status"] = answer.verification_status
            answer.answer_json = payload
            answer.verification_status = "failed"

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
        self._invalidate_stale_answers(stored.id)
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
