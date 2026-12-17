from __future__ import annotations

import logging
import math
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
    ServiceUnavailableError,
    UnprocessableError,
    UpstreamError,
    UpstreamTimeoutError,
)
from app.interfaces import (
    ANSWER_SCHEMA,
    ClaimResult,
    GenerationError,
    PipelineError,
    RetrievedChunk,
    ValidatedCitation,
    ValidationResult,
)
from app.models import Answer, Chunk, Citation, Paper, Query
from app.schemas.ask import AskCitation, AskResponse
from app.services.search_service import assert_paper_searchable, release_paper_snapshot

logger = logging.getLogger("trail.qa")

INSUFFICIENT_MESSAGE = (
    "The paper does not contain enough evidence to answer this question."
)

_PROVIDER_ERROR_CODES = frozenset(
    {
        "invalid_model_output",
        "output_truncated",
        "provider_blocked",
        "provider_error",
        "provider_not_configured",
        "provider_timeout",
        "rate_limited",
    }
)
# Client-visible provider error metadata only.  Upstream free-text fields
# (``body``, ``error_message``, ``error_status``, ``error_code`` ...) stay on
# the internal exception and in provider logs; they are never forwarded to
# API clients because they can contain upstream internals or private data.
_SAFE_PROVIDER_DETAIL_KEYS = frozenset(
    {
        "actual",
        "attempt",
        "block_reason",
        "candidates_token_count",
        "cause",
        "claim_index",
        "expected",
        "field",
        "finish_reason",
        "keys",
        "missing",
        "position",
        "prompt_token_count",
        "provider",
        "retry_after_seconds",
        "status",
        "total_token_count",
        "type",
        "unexpected",
    }
)
_MAX_SAFE_DETAIL_STRING = 200
_MAX_SAFE_DETAIL_ITEMS = 50
_DROP_DETAIL_VALUE = object()


def _sanitize_detail_value(value: Any, depth: int = 0) -> Any:
    """Bound and copy a JSON-safe metadata value for a client response."""

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else _DROP_DETAIL_VALUE
    if isinstance(value, str):
        return value[:_MAX_SAFE_DETAIL_STRING]
    if depth >= 2:
        return _DROP_DETAIL_VALUE
    if isinstance(value, (list, tuple)):
        items = []
        for item in value[:_MAX_SAFE_DETAIL_ITEMS]:
            cleaned = _sanitize_detail_value(item, depth + 1)
            if cleaned is not _DROP_DETAIL_VALUE:
                items.append(cleaned)
        return items
    if isinstance(value, dict):
        cleaned_dict: dict[str, Any] = {}
        for key, item in list(value.items())[:_MAX_SAFE_DETAIL_ITEMS]:
            if not isinstance(key, str):
                continue
            cleaned = _sanitize_detail_value(item, depth + 1)
            if cleaned is not _DROP_DETAIL_VALUE:
                cleaned_dict[key[:100]] = cleaned
        return cleaned_dict
    return _DROP_DETAIL_VALUE


def _sanitize_provider_details(details: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key in sorted(_SAFE_PROVIDER_DETAIL_KEYS):
        if key not in details:
            continue
        value = _sanitize_detail_value(details[key])
        if value is not _DROP_DETAIL_VALUE:
            sanitized[key] = value
    return sanitized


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
        had_transaction = self.session.in_transaction()
        paper = assert_paper_searchable(
            self.session, self.settings, paper_id, self.research_session_id
        )
        # ``assert_paper_searchable`` loaded the row through this request
        # session, which autobegins a transaction and checks out a pooled DB
        # connection.  Detach the loaded snapshot and end that read
        # transaction before embedding, retrieval and the Gemini call so Ask
        # never starves the pool while waiting on upstream work.
        release_paper_snapshot(self.session, paper, had_transaction=had_transaction)
        candidate_limit = limit or self.settings.retrieval_candidate_limit
        started = time.perf_counter()
        # Per-stage timings for diagnostics (persisted in answer_json and
        # logged after persistence).  The Query row is deliberately NOT
        # created/flushed up front: a generation failure therefore leaves no
        # orphaned rows, and a paper deleted mid-flight still surfaces as the
        # same 409 at persistence via the paper foreign key.
        timings_ms: dict[str, int] = {}

        stage_started = time.perf_counter()
        try:
            candidates = self.services.rag.retriever.retrieve(
                question,
                [paper.id],
                candidate_limit,
                paper.index_version,
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc
        timings_ms["retrieval_ms"] = self._stage_elapsed(stage_started)

        if not candidates:
            latency = self._elapsed(started)
            validation = self._insufficient_validation()
            persist_started = time.perf_counter()
            answer = self._persist_answer_guarded(
                paper,
                validation,
                [],
                latency,
                question=question,
                candidate_limit=candidate_limit,
                stage_timings_ms=dict(timings_ms),
            )
            timings_ms["persistence_ms"] = self._stage_elapsed(persist_started)
            self._log_ask_completed(answer, paper, validation, [], 0, None, timings_ms)
            return self._build_response(answer, paper, validation, [], latency)

        stage_started = time.perf_counter()
        try:
            context = self.services.rag.context_builder.build(
                candidates,
                question,
                max_chunks=8,
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc
        timings_ms["context_ms"] = self._stage_elapsed(stage_started)

        if not context.chunks or not context.prompt.strip():
            latency = self._elapsed(started)
            validation = self._insufficient_validation()
            persist_started = time.perf_counter()
            answer = self._persist_answer_guarded(
                paper,
                validation,
                candidates,
                latency,
                question=question,
                candidate_limit=candidate_limit,
                stage_timings_ms=dict(timings_ms),
            )
            timings_ms["persistence_ms"] = self._stage_elapsed(persist_started)
            self._log_ask_completed(
                answer, paper, validation, candidates, 0, None, timings_ms
            )
            return self._build_response(answer, paper, validation, candidates, latency)

        stage_started = time.perf_counter()
        try:
            model_output = self.services.rag.generator.generate_structured(
                context.prompt, ANSWER_SCHEMA
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc
        timings_ms["generation_ms"] = self._stage_elapsed(stage_started)

        stage_started = time.perf_counter()
        try:
            validation = self.services.rag.validator.validate(
                model_output, context.chunks
            )
        except PipelineError as exc:
            raise self._upstream_error(exc) from exc

        validation = self._sanitize_validation(validation, candidates, paper)
        timings_ms["validation_ms"] = self._stage_elapsed(stage_started)
        latency = self._elapsed(started)
        generation_metadata = getattr(model_output, "generation_metadata", None)
        if not isinstance(generation_metadata, dict):
            generation_metadata = None

        persist_started = time.perf_counter()
        answer = self._persist_answer_guarded(
            paper,
            validation,
            candidates,
            latency,
            model_output,
            question=question,
            candidate_limit=candidate_limit,
            stage_timings_ms=dict(timings_ms),
            generation_metadata=generation_metadata,
        )
        timings_ms["persistence_ms"] = self._stage_elapsed(persist_started)
        self._log_ask_completed(
            answer,
            paper,
            validation,
            candidates,
            len(context.chunks),
            generation_metadata,
            timings_ms,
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

    def _stage_elapsed(self, started: float) -> int:
        return int((time.perf_counter() - started) * 1000)

    def _generator_identity(self) -> tuple[str, str]:
        """Actual generator provenance, falling back to configuration.

        Persisted/response provenance must describe the component that
        produced (or was configured to produce) the answer.  Real providers
        expose ``provider_name``/``model_name``; test doubles and degraded
        placeholders fall back to settings so existing contracts hold.
        """

        generator = getattr(getattr(self.services, "rag", None), "generator", None)
        provider = (
            getattr(generator, "provider_name", None) or self.settings.llm_provider
        )
        model = getattr(generator, "model_name", None) or self.settings.llm_model
        return str(provider), str(model)

    def _log_ask_completed(
        self,
        answer: Answer,
        paper: Paper,
        validation: ValidationResult,
        candidates: list[RetrievedChunk],
        context_chunk_count: int,
        generation_metadata: dict[str, Any] | None,
        timings_ms: dict[str, int],
    ) -> None:
        """One structured, content-free diagnostics line per completed Ask.

        Logs ids, stage durations, counts and token usage only -- never the
        question, answer text, quotes, API keys or session tokens.
        """

        metadata = generation_metadata or {}
        logger.info(
            "ask_completed answer_id=%s paper_id=%s status=%s "
            "retrieval_ms=%s context_ms=%s generation_ms=%s validation_ms=%s "
            "persistence_ms=%s candidates=%d context_chunks=%d attempts=%s "
            "finish_reason=%s prompt_tokens=%s output_tokens=%s dropped_claims=%d",
            answer.id,
            paper.id,
            validation.verification_status,
            timings_ms.get("retrieval_ms"),
            timings_ms.get("context_ms"),
            timings_ms.get("generation_ms"),
            timings_ms.get("validation_ms"),
            timings_ms.get("persistence_ms"),
            len(candidates),
            context_chunk_count,
            metadata.get("attempts"),
            metadata.get("finish_reason"),
            metadata.get("prompt_token_count"),
            metadata.get("candidates_token_count"),
            validation.dropped_claim_count,
        )

    def _upstream_error(self, exc: PipelineError) -> AppError:
        details = (
            _sanitize_provider_details(exc.details)
            if isinstance(exc, GenerationError) or exc.code in _PROVIDER_ERROR_CODES
            else exc.details
        )
        if exc.code == "provider_not_configured":
            return ServiceUnavailableError(exc.message, code=exc.code, details=details)
        if exc.code == "index_incompatible":
            return UnprocessableError(exc.message, code=exc.code, details=details)
        if exc.code == "embedding_input_too_long":
            # The question itself exceeds the embedding model's input limit:
            # a client error (422), not an upstream failure.
            return UnprocessableError(exc.message, code=exc.code, details=details)
        if exc.code == "rate_limited":
            return AppError(
                exc.message,
                code=exc.code,
                status_code=429,
                details=details,
            )
        if "timeout" in exc.code.lower():
            return UpstreamTimeoutError(exc.message, code=exc.code, details=details)
        return UpstreamError(exc.message, code=exc.code, details=details)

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
        paper: Paper,
        validation: ValidationResult,
        candidates: list[RetrievedChunk],
        latency_ms: int,
        model_output: dict[str, Any] | None = None,
        *,
        question: str,
        candidate_limit: int,
        stage_timings_ms: dict[str, int] | None = None,
        generation_metadata: dict[str, Any] | None = None,
    ) -> Answer:
        """Persist, mapping FK failures from a concurrent deletion to 409.

        If the paper (or a cited chunk) is deleted between retrieval and
        persistence, Postgres FK checks reject the query/answer/citation
        inserts; rolling back leaves no orphaned rows behind.  This is the
        single persistence point for an Ask: generation retries happen
        before it, so retries can never duplicate an answer.
        """

        try:
            return self._persist_answer(
                paper,
                validation,
                candidates,
                latency_ms,
                model_output,
                question=question,
                candidate_limit=candidate_limit,
                stage_timings_ms=stage_timings_ms,
                generation_metadata=generation_metadata,
            )
        except IntegrityError as exc:
            self.session.rollback()
            raise self._paper_deleted_conflict(paper) from exc

    def _persist_answer(
        self,
        paper: Paper,
        validation: ValidationResult,
        candidates: list[RetrievedChunk],
        latency_ms: int,
        model_output: dict[str, Any] | None = None,
        *,
        question: str,
        candidate_limit: int,
        stage_timings_ms: dict[str, int] | None = None,
        generation_metadata: dict[str, Any] | None = None,
    ) -> Answer:
        query = Query(
            paper_id=paper.id,
            session_id=paper.session_id,
            question=question,
            params={"limit": candidate_limit},
        )
        self.session.add(query)
        self.session.flush()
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
        if stage_timings_ms:
            answer_json["stage_timings_ms"] = dict(stage_timings_ms)
        if generation_metadata:
            answer_json["generation"] = {
                key: generation_metadata[key]
                for key in (
                    "attempts",
                    "finish_reason",
                    "prompt_token_count",
                    "candidates_token_count",
                    "total_token_count",
                    "http_status",
                    "parse_validation_ms",
                )
                if key in generation_metadata
            }
        provider_name, model_name = self._generator_identity()

        answer = Answer(
            query_id=query.id,
            session_id=paper.session_id,
            answer_text=validation.answer_text,
            answer_json=answer_json,
            provider=provider_name,
            model=model_name,
            input_tokens=(
                generation_metadata.get("prompt_token_count")
                if generation_metadata
                else None
            ),
            output_tokens=(
                generation_metadata.get("candidates_token_count")
                if generation_metadata
                else None
            ),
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
            # Echo the provenance persisted on the Answer so the immediate
            # response and later GET /answers/{id} can never disagree.
            provider=answer.provider,
            model=answer.model,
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
