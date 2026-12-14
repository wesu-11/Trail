from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable


class PipelineError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str = "pipeline_failed",
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.retryable = retryable
        self.details = details or {}


class IngestionError(PipelineError):
    pass


class RetrievalError(PipelineError):
    pass


class GenerationError(PipelineError):
    pass


@dataclass(slots=True)
class DiscoveryPaper:
    external_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    url: str = ""
    source: str = "arxiv"
    published: date | None = None
    abstract: str | None = None
    pdf_url: str | None = None
    categories: list[str] = field(default_factory=list)
    doi: str | None = None
    venue: str | None = None


@runtime_checkable
class DiscoveryProvider(Protocol):
    def search(self, query: str, limit: int, offset: int) -> list[DiscoveryPaper]: ...

    def get_paper(self, external_id: str) -> DiscoveryPaper | None: ...


@dataclass(slots=True)
class IngestionRequest:
    paper_id: uuid.UUID
    document_id: uuid.UUID
    external_id: str
    pdf_url: str
    title: str
    authors: list[Any]
    data_dir: str
    deadline_seconds: float
    cancel_event: threading.Event | None = field(default=None, repr=False)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise IngestionError(
                "Ingestion was cancelled.",
                code="ingestion_cancelled",
                retryable=True,
            )


@dataclass(slots=True)
class ChunkDraft:
    chunk_index: int
    text: str
    embedding: list[float]
    section_path: str | None = None
    section_level: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    token_count: int | None = None
    quality_flags: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


@dataclass(slots=True)
class IngestionResult:
    storage_path: str
    content_hash: str
    chunks: list[ChunkDraft]
    embedding_model: str
    embedding_revision: str
    embedding_dim: int
    embedding_normalized: bool
    index_version: str
    chunking_version: str
    page_count: int | None = None
    references: list[Any] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    processing_time_ms: int | None = None
    parser_name: str | None = None
    parser_version: str | None = None


@runtime_checkable
class IngestionPipeline(Protocol):
    def process(self, request: IngestionRequest) -> IngestionResult: ...


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: uuid.UUID
    paper_id: uuid.UUID
    text: str
    score: float
    section_path: str | None = None
    section_level: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    token_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Retriever(Protocol):
    def retrieve(
        self,
        question: str,
        paper_ids: list[uuid.UUID],
        limit: int,
        index_version: str,
    ) -> list[RetrievedChunk]: ...


@dataclass(slots=True)
class ContextBundle:
    prompt: str
    chunks: list[RetrievedChunk]
    estimated_tokens: int = 0
    warnings: list[str] = field(default_factory=list)


@runtime_checkable
class ContextBuilder(Protocol):
    def build(
        self,
        chunks: list[RetrievedChunk],
        question: str,
        *,
        token_budget: int = 6000,
        max_chunks: int = 8,
    ) -> ContextBundle: ...


@runtime_checkable
class LLMProvider(Protocol):
    provider_name: str
    model_name: str

    def generate_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> dict[str, Any]: ...


@dataclass(slots=True)
class ClaimResult:
    text: str
    chunk_id: uuid.UUID | None
    verified: bool
    reason: str | None = None


@dataclass(slots=True)
class ValidatedCitation:
    """A verified citation.

    Coordinate contract: ``char_start``/``char_end`` produced by the citation
    validator are **chunk-relative** offsets into the cited chunk's text
    (``chunk.text[char_start:char_end] == quote``).  The QA service converts
    them to document offsets (``chunk.char_start + span``) before persistence
    and API responses; persisted/API values are therefore document-relative
    or ``None`` when the chunk's document offset is unknown — never
    chunk-relative.
    """

    chunk_id: uuid.UUID
    claim_index: int
    quote: str
    support_status: str
    verification_method: str = "quote_match"
    char_start: int | None = None
    char_end: int | None = None


@dataclass(slots=True)
class ValidationResult:
    answer_text: str
    verification_status: str
    insufficient_evidence: bool
    claims: list[ClaimResult] = field(default_factory=list)
    citations: list[ValidatedCitation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dropped_claim_count: int = 0


@runtime_checkable
class CitationValidator(Protocol):
    def validate(
        self,
        model_output: dict[str, Any],
        retrieved_chunks: list[RetrievedChunk],
    ) -> ValidationResult: ...


@dataclass(slots=True)
class RagServices:
    ingestion: IngestionPipeline
    retriever: Retriever
    context_builder: ContextBuilder
    generator: LLMProvider
    validator: CitationValidator


@dataclass(slots=True)
class AppServices:
    discovery: DiscoveryProvider
    rag: RagServices


ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer", "claims", "insufficient_evidence", "reason"],
    "properties": {
        "answer": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text", "chunk_id", "quote"],
                "properties": {
                    "text": {"type": "string"},
                    "chunk_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
            },
        },
        "insufficient_evidence": {"type": "boolean"},
        "reason": {"type": ["string", "null"]},
    },
}
