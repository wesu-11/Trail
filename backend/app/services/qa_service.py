from __future__ import annotations

import time
import uuid
from dataclasses import replace
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.config import Settings
from app.errors import (
    AnswerNotFoundError,
    AppError,
    ConflictError,
    UnprocessableError,
    UpstreamError,
    UpstreamTimeoutError,
)
from app.interfaces import (
    ANSWER_SCHEMA,
    ClaimResult,
    PipelineError,
    RetrievedChunk,
    ValidatedCitation,
    ValidationResult,
)
from app.models import Answer, Chunk, Citation, Paper, Query
from app.schemas.ask import AskCitation, AskResponse
from app.services.search_service import assert_paper_searchable

INSUFFICIENT_MESSAGE = (
    "The paper does not contain enough evidence to answer this question."
)


def _unique_occurrence(text: str, quote: str) -> int | None:
    """Offset of ``quote`` in ``text`` iff it occurs exactly once (overlaps count)."""

    if not quote:
        return None
    first = text.find(quote)
    if first < 0 or text.find(quote, first + 1) >= 0:
        return None
    return first


class QAService:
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

    def ask(
        self,
        paper_id: uuid.UUID,
        question: str,
        *,
        limit: int | None = None,
    ) -> AskResponse:
        paper = assert_paper_searchable(
            self.session, self.settings, paper_id, self.research_session_id
        )
        candidate_limit = limit or self.settings.retrieval_candidate_limit
        started = time.perf_counter()

        query = Query(
            paper_id=paper.id,
            session_id=paper.session_id,
            question=question,
            params={"limit": candidate_limit},
        )
        self.session.add(query)
        try:
            self.session.flush()
        except IntegrityError as exc:
            self.session.rollback()
            raise self._paper_deleted_conflict(paper) from exc

        try:
            candidates = self.services.rag.retriever.retrieve(
                question,
                [paper.id],
                candidate_limit,
                paper.index_version,
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc

        if not candidates:
            latency = self._elapsed(started)
            validation = self._insufficient_validation()
            answer = self._persist_answer_guarded(query, paper, validation, [], latency)
            return self._build_response(answer, paper, validation, [], latency)

        try:
            context = self.services.rag.context_builder.build(
                candidates,
                question,
                max_chunks=8,
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc

        if not context.chunks or not context.prompt.strip():
            latency = self._elapsed(started)
            validation = self._insufficient_validation()
            answer = self._persist_answer_guarded(
                query, paper, validation, candidates, latency
            )
            return self._build_response(answer, paper, validation, candidates, latency)

        try:
            model_output = self.services.rag.generator.generate_structured(
                context.prompt, ANSWER_SCHEMA
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc

        try:
            validation = self.services.rag.validator.validate(
                model_output, context.chunks
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc

        validation = self._sanitize_validation(validation, candidates, paper)
        latency = self._elapsed(started)
        answer = self._persist_answer_guarded(
            query, paper, validation, candidates, latency, model_output
        )
        return self._build_response(answer, paper, validation, candidates, latency)

    def get_answer(self, answer_id: uuid.UUID) -> AskResponse:
        answer = self.session.scalar(
            select(Answer)
            .options(
                selectinload(Answer.query).selectinload(Query.paper),
                selectinload(Answer.citations),
            )
            .where(Answer.id == answer_id)
        )
        if answer is None or answer.query is None or answer.query.paper is None:
            raise AnswerNotFoundError(details={"answer_id": str(answer_id)})
        # Answers are private to their owning session: another session gets
        # the same 404 as a missing answer.
        if answer.query.paper.session_id != self.research_session_id:
            raise AnswerNotFoundError(details={"answer_id": str(answer_id)})

        paper = answer.query.paper
        chunk_ids = [citation.chunk_id for citation in answer.citations]
        chunks: dict[uuid.UUID, Chunk] = {}
        if chunk_ids:
            for chunk in self.session.scalars(
                select(Chunk).where(Chunk.id.in_(chunk_ids))
            ):
                if chunk.paper_id == paper.id:
                    chunks[chunk.id] = chunk

        answer_json = answer.answer_json or {}
        warnings = list(answer_json.get("warnings", []))
        stale = bool(answer_json.get("stale")) or (
            answer.index_version != paper.index_version
        )
        citations = []
        for citation in sorted(answer.citations, key=lambda c: c.claim_index):
            if citation.support_status != "verified":
                continue
            chunk = chunks.get(citation.chunk_id)
            if chunk is None:
                continue
            citations.append(
                AskCitation(
                    chunk_id=chunk.id,
                    paper_id=chunk.paper_id,
                    title=paper.title,
                    section_path=chunk.section_path,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    quote=citation.quote,
                    support_status=citation.support_status,
                )
            )

        answer_text = answer.answer_text
        verification_status = answer.verification_status
        insufficient_evidence = bool(answer_json.get("insufficient_evidence", False))
        if stale:
            verification_status = "failed"
            insufficient_evidence = True
            citations = []
            warnings.append("answer_stale")
            answer_text = (
                "This answer is stale because the paper was reprocessed under "
                "a different index version."
            )
        elif verification_status in {"verified", "partial"} and not citations:
            verification_status = "failed"
            insufficient_evidence = True
            warnings.append("citations_missing")
            answer_text = (
                "This answer can no longer be verified because its supporting "
                "citations are missing."
            )

        return AskResponse(
            answer_id=answer.id,
            answer=answer_text,
            insufficient_evidence=insufficient_evidence,
            verification_status=verification_status,
            paper_id=paper.id,
            title=paper.title,
            citations=citations,
            warnings=warnings,
            provider=answer.provider,
            model=answer.model,
            prompt_version=answer.prompt_version,
            embedding_model=answer.embedding_model,
            index_version=answer.index_version,
            chunking_version=answer.chunking_version,
            latency_ms=answer.latency_ms,
        )

    def _elapsed(self, started: float) -> int:
        return int((time.perf_counter() - started) * 1000)

    def _upstream_error(self, exc: PipelineError) -> AppError:
        if exc.code == "index_incompatible":
            return UnprocessableError(exc.message, code=exc.code, details=exc.details)
        if "timeout" in exc.code.lower():
            return UpstreamTimeoutError(exc.message, code=exc.code, details=exc.details)
        return UpstreamError(exc.message, code=exc.code, details=exc.details)

    def _sanitize_validation(
        self,
        validation: ValidationResult,
        candidates: list[RetrievedChunk],
        paper: Paper,
    ) -> ValidationResult:
        candidate_map = {
            chunk.chunk_id: chunk for chunk in candidates if chunk.paper_id == paper.id
        }
        warnings = list(validation.warnings)
        dropped = validation.dropped_claim_count
        if validation.verification_status == "failed":
            return ValidationResult(
                answer_text=validation.answer_text,
                verification_status="failed",
                insufficient_evidence=True,
                claims=[],
                citations=[],
                warnings=warnings,
                dropped_claim_count=dropped,
            )
        if (
            validation.insufficient_evidence
            or validation.verification_status == "insufficient"
        ):
            # Rejected claims are recorded for diagnostics; only a *verified*
            # claim (or citation) contradicts an insufficient status.
            if (
                any(claim.verified for claim in validation.claims)
                or validation.citations
            ):
                warnings.append("inconsistent_insufficient_evidence")
            return ValidationResult(
                answer_text=INSUFFICIENT_MESSAGE,
                verification_status="insufficient",
                insufficient_evidence=True,
                claims=[],
                citations=[],
                warnings=warnings,
                dropped_claim_count=dropped,
            )

        citations_by_claim: dict[int, list[ValidatedCitation]] = {}
        for citation in validation.citations:
            if citation.support_status != "verified":
                continue
            chunk = candidate_map.get(citation.chunk_id)
            if chunk is None:
                warnings.append("invalid_citations_dropped")
                continue
            if not citation.quote or citation.quote not in chunk.text:
                warnings.append("invalid_citations_dropped")
                continue
            citations_by_claim.setdefault(citation.claim_index, []).append(citation)

        accepted_claims: list[ClaimResult] = []
        accepted_citations: list[ValidatedCitation] = []
        for claim_index, claim in enumerate(validation.claims):
            citations = citations_by_claim.get(claim_index, [])
            if not claim.verified:
                dropped += 1
                continue
            if len(citations) != 1:
                dropped += 1
                reason = (
                    "multiple_verified_citations"
                    if citations
                    else "missing_verified_citation"
                )
                warnings.append(reason)
                continue
            citation = citations[0]
            chunk = candidate_map[citation.chunk_id]
            accepted_claims.append(
                ClaimResult(
                    text=claim.text,
                    chunk_id=citation.chunk_id,
                    verified=True,
                )
            )
            accepted_citations.append(self._locate_citation(citation, chunk))

        if not accepted_claims:
            warnings.append("no_valid_claims")
            return ValidationResult(
                answer_text=INSUFFICIENT_MESSAGE,
                verification_status="insufficient",
                insufficient_evidence=True,
                claims=[],
                citations=[],
                warnings=warnings,
                dropped_claim_count=dropped,
            )

        status = (
            "verified" if len(accepted_claims) == len(validation.claims) else "partial"
        )
        # Rebuild from the accepted claims: the validator's prose is never
        # trusted beyond the claims that were actually verified.
        answer_text = " ".join(claim.text for claim in accepted_claims)
        return ValidationResult(
            answer_text=answer_text,
            verification_status=status,
            insufficient_evidence=False,
            claims=accepted_claims,
            citations=accepted_citations,
            warnings=warnings,
            dropped_claim_count=dropped,
        )

    def _locate_citation(
        self,
        citation: ValidatedCitation,
        chunk: RetrievedChunk,
    ) -> ValidatedCitation:
        """Convert a validator span to document offsets.

        Validator spans are chunk-relative (see ``ValidatedCitation``).  Use
        the validated span when it slices the chunk to the stored quote;
        otherwise fall back to ``str.find`` only when the quote occurs
        exactly once in the chunk — an ambiguous match must not guess an
        occurrence.  The result is a document offset, or ``None`` when no
        unique span is known or the chunk's document offset is unknown —
        chunk-relative values must never leak into persistence or API
        responses, which share the document-offset meaning.
        """

        start = citation.char_start
        end = citation.char_end
        span_valid = (
            start is not None
            and end is not None
            and 0 <= start < end <= len(chunk.text)
            and chunk.text[start:end] == citation.quote
        )
        if not span_valid:
            offset = _unique_occurrence(chunk.text, citation.quote)
            if offset is not None:
                start, end = offset, offset + len(citation.quote)
                span_valid = True
        if span_valid and chunk.char_start is not None:
            char_start = chunk.char_start + start
            char_end = chunk.char_start + end
        else:
            char_start = char_end = None
        return replace(
            citation,
            support_status="verified",
            char_start=char_start,
            char_end=char_end,
        )

    def _insufficient_validation(self) -> ValidationResult:
        return ValidationResult(
            answer_text=INSUFFICIENT_MESSAGE,
            verification_status="insufficient",
            insufficient_evidence=True,
        )

    @staticmethod
    def _paper_deleted_conflict(paper: Paper) -> ConflictError:
        return ConflictError(
            "The paper was deleted while the question was being processed.",
            code="paper_deleted",
            details={"paper_id": str(paper.id)},
        )

    def _persist_answer_guarded(
        self,
        query: Query,
        paper: Paper,
        validation: ValidationResult,
        candidates: list[RetrievedChunk],
        latency_ms: int,
        model_output: dict[str, Any] | None = None,
    ) -> Answer:
        """Persist, mapping FK failures from a concurrent deletion to 409.

        If the paper (or a cited chunk) is deleted between retrieval and
        persistence, Postgres FK checks reject the query/answer/citation
        inserts; rolling back leaves no orphaned rows behind.
        """

        try:
            return self._persist_answer(
                query, paper, validation, candidates, latency_ms, model_output
            )
        except IntegrityError as exc:
            self.session.rollback()
            raise self._paper_deleted_conflict(paper) from exc

    def _persist_answer(
        self,
        query: Query,
        paper: Paper,
        validation: ValidationResult,
        candidates: list[RetrievedChunk],
        latency_ms: int,
        model_output: dict[str, Any] | None = None,
    ) -> Answer:
        answer_json = {
            "answer": validation.answer_text,
            "insufficient_evidence": validation.insufficient_evidence,
            "verification_status": validation.verification_status,
            "claims": [
                {
                    "text": claim.text,
                    "chunk_id": str(claim.chunk_id) if claim.chunk_id else None,
                    "verified": claim.verified,
                    "reason": claim.reason,
                }
                for claim in validation.claims
            ],
            "dropped_claim_count": validation.dropped_claim_count,
            "warnings": list(validation.warnings),
        }
        if model_output is not None:
            answer_json["raw_model_output"] = model_output

        answer = Answer(
            query_id=query.id,
            session_id=paper.session_id,
            answer_text=validation.answer_text,
            answer_json=answer_json,
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
            prompt_version=self.settings.prompt_version,
            embedding_model=self.settings.embedding_model,
            index_version=paper.index_version,
            chunking_version=self.settings.chunking_version,
            verification_status=validation.verification_status,
            retrieved_chunk_ids=[
                chunk.chunk_id for chunk in candidates if chunk.paper_id == paper.id
            ],
            latency_ms=latency_ms,
        )
        self.session.add(answer)
        self.session.flush()

        candidate_map = {
            chunk.chunk_id: chunk for chunk in candidates if chunk.paper_id == paper.id
        }
        seen: set[tuple[int, uuid.UUID]] = set()
        for citation in validation.citations:
            if citation.chunk_id not in candidate_map:
                continue
            key = (citation.claim_index, citation.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            self.session.add(
                Citation(
                    answer_id=answer.id,
                    session_id=paper.session_id,
                    claim_index=citation.claim_index,
                    chunk_id=citation.chunk_id,
                    quote=citation.quote,
                    char_start=citation.char_start,
                    char_end=citation.char_end,
                    support_status=citation.support_status,
                    verification_method=citation.verification_method,
                )
            )
        self.session.commit()
        return answer

    def _build_response(
        self,
        answer: Answer,
        paper: Paper,
        validation: ValidationResult,
        candidates: list[RetrievedChunk],
        latency_ms: int,
    ) -> AskResponse:
        chunk_map = {
            chunk.chunk_id: chunk for chunk in candidates if chunk.paper_id == paper.id
        }
        citations = [
            self._citation(citation, chunk_map, paper.title)
            for citation in validation.citations
            if citation.support_status == "verified" and citation.chunk_id in chunk_map
        ]
        return AskResponse(
            answer_id=answer.id,
            answer=validation.answer_text,
            insufficient_evidence=validation.insufficient_evidence,
            verification_status=validation.verification_status,
            paper_id=paper.id,
            title=paper.title,
            citations=citations,
            warnings=list(validation.warnings),
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
            prompt_version=self.settings.prompt_version,
            embedding_model=self.settings.embedding_model,
            index_version=paper.index_version,
            chunking_version=self.settings.chunking_version,
            latency_ms=latency_ms,
        )

    def _citation(
        self,
        citation: ValidatedCitation,
        chunk_map: dict[uuid.UUID, RetrievedChunk],
        title: str,
    ) -> AskCitation:
        chunk = chunk_map[citation.chunk_id]
        return AskCitation(
            chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            title=title,
            section_path=chunk.section_path,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            char_start=citation.char_start,
            char_end=citation.char_end,
            quote=citation.quote,
            support_status=citation.support_status,
        )
