from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import replace
from datetime import date

from app.interfaces import (
    AppServices,
    ClaimResult,
    ContextBundle,
    DiscoveryPaper,
    GenerationError,
    IngestionError,
    IngestionRequest,
    IngestionResult,
    RagServices,
    RetrievedChunk,
    ValidatedCitation,
    ValidationResult,
)

SAMPLE_TEXT = "The model used a dropout rate of 0.5. This is the method section."
SAMPLE_QUOTE = "dropout rate of 0.5"
SAMPLE_CHUNK_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")


def sample_paper(external_id: str = "2401.00001") -> DiscoveryPaper:
    return DiscoveryPaper(
        external_id=external_id,
        title="Example Paper",
        authors=["First Author", "Second Author"],
        url=f"https://arxiv.org/abs/{external_id}",
        source="arxiv",
        published=date(2024, 1, 1),
        abstract="Optional abstract text.",
        pdf_url=f"https://arxiv.org/pdf/{external_id}",
    )


class FakeDiscovery:
    def __init__(self) -> None:
        self.papers = [sample_paper()]
        self.search_calls: list[tuple[str, int, int]] = []
        self.get_calls: list[str] = []

    def search(self, query: str, limit: int, offset: int) -> list[DiscoveryPaper]:
        self.search_calls.append((query, limit, offset))
        return self.papers[offset : offset + limit]

    def get_paper(self, external_id: str) -> DiscoveryPaper | None:
        self.get_calls.append(external_id)
        for paper in self.papers:
            if paper.external_id == external_id:
                return paper
        return None


class FakeIngestion:
    def __init__(self, settings=None, manager=None) -> None:
        self.settings = settings
        self.calls = manager.list() if manager else []
        self.error: Exception | None = None
        self.chunk_count = 2
        self.delay = 0.0
        self.honor_cancel = True
        self.metadata: dict[str, object] = {}
        self.content_hash = "a" * 64
        self.warnings: list[str] = []
        self.parser_name = "fake-parser"
        self.parser_version = "1.0"
        self.duplicate_chunk_index = False
        # Worker-failure simulation: hard-exit the child, kill it with a
        # signal, make the raised exception unpicklable *after* it reached
        # the child, or return a result that cannot be pickled back.
        self.exit_code: int | None = None
        self.kill_signal: int | None = None
        self.unpicklable_error = False
        self.unpicklable_result = False
        self.started = manager.Event() if manager else threading.Event()
        self.finished = manager.Event() if manager else threading.Event()
        self.finished.set()

    def _metadata(self, name: str, default):
        if name in self.metadata:
            return self.metadata[name]
        if self.settings is None:
            return default
        return getattr(self.settings, name)

    def process(self, request: IngestionRequest) -> IngestionResult:
        self.calls.append(replace(request, cancel_event=None))
        self.finished.clear()
        self.started.set()
        try:
            if self.delay > 0:
                if self.honor_cancel and request.cancel_event is not None:
                    cancelled = request.cancel_event.wait(self.delay)
                    if cancelled:
                        raise IngestionError(
                            "Ingestion cancelled.",
                            code="ingestion_cancelled",
                            retryable=True,
                        )
                else:
                    time.sleep(self.delay)
            request.raise_if_cancelled()
            if self.kill_signal is not None:
                os.kill(os.getpid(), self.kill_signal)
            if self.exit_code is not None:
                os._exit(self.exit_code)
            if self.error is not None:
                if self.unpicklable_error:
                    # Attach a lock in the child only: the exception travels
                    # to the worker fine, but cannot be pickled back.
                    self.error.extra_state = threading.Lock()
                raise self.error
            embedding_dim = self._metadata("embedding_dim", 384)
            chunks = []
            for index in range(self.chunk_count):
                chunk_index = 0 if self.duplicate_chunk_index else index
                chunks.append(
                    {
                        "chunk_index": chunk_index,
                        "text": SAMPLE_TEXT,
                        "embedding": [0.01] * embedding_dim,
                        "section_path": "3 Method",
                        "section_level": 1,
                        "page_start": 4,
                        "page_end": 4,
                        "char_start": 1200,
                        "char_end": 1800,
                        "token_count": 12,
                        "quality_flags": None,
                        "metadata": None,
                    }
                )
            return IngestionResult(
                storage_path=f"/data/{request.external_id}.pdf",
                content_hash=self.content_hash,
                chunks=[_chunk(chunk) for chunk in chunks],
                embedding_model=self._metadata("embedding_model", "all-MiniLM-L6-v2"),
                embedding_revision=self._metadata(
                    "embedding_revision", "test-revision"
                ),
                embedding_dim=embedding_dim,
                embedding_normalized=self._metadata("embedding_normalized", True),
                index_version=self._metadata(
                    "index_version", "minilm-l6-v2__dim384__chunk-v4"
                ),
                chunking_version=self._metadata("chunking_version", "v4"),
                page_count=8,
                references=["Reference one", "Reference two"],
                warnings=(
                    [threading.Lock()]
                    if self.unpicklable_result
                    else list(self.warnings)
                ),
                processing_time_ms=250,
                parser_name=self.parser_name,
                parser_version=self.parser_version,
            )
        finally:
            self.finished.set()

    def fail(self, error: Exception) -> None:
        self.error = error


def _chunk(data: dict):
    from app.interfaces import ChunkDraft

    return ChunkDraft(**data)


class FakeRetriever:
    def __init__(self) -> None:
        self.empty = False
        self.error: Exception | None = None
        self.calls: list[tuple[str, list[uuid.UUID], int, str]] = []
        self.chunk_id = SAMPLE_CHUNK_ID
        self.text = SAMPLE_TEXT
        self.score = 0.82

    def retrieve(
        self,
        question: str,
        paper_ids: list[uuid.UUID],
        limit: int,
        index_version: str,
    ) -> list[RetrievedChunk]:
        self.calls.append((question, paper_ids, limit, index_version))
        if self.error is not None:
            raise self.error
        if self.empty or not paper_ids:
            return []
        return [
            RetrievedChunk(
                chunk_id=self.chunk_id,
                paper_id=paper_ids[0],
                text=self.text,
                score=self.score,
                section_path="3 Method",
                page_start=4,
                page_end=4,
                char_start=1200,
                char_end=1800,
            )
        ]


class FakeContextBuilder:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.calls = 0

    def build(
        self,
        chunks: list[RetrievedChunk],
        question: str,
        *,
        token_budget: int = 6000,
        max_chunks: int = 8,
    ) -> ContextBundle:
        self.calls += 1
        if self.error is not None:
            raise self.error
        prompt = "\n\n".join(f"[{chunk.chunk_id}] {chunk.text}" for chunk in chunks)
        return ContextBundle(prompt=prompt, chunks=chunks, estimated_tokens=50)


class _MetadataOutput(dict):
    """Dict output carrying a ``generation_metadata`` attribute (Task 6)."""

    generation_metadata: dict | None = None


class FakeGenerator:
    provider_name = "fake"
    model_name = "fake-model"

    def __init__(self) -> None:
        self.error: Exception | None = None
        # Per-call overrides for repair tests (consumed in order; a ``None``
        # entry means "this call succeeds", then the plain ``error``/``output``
        # fields apply again).
        self.error_sequence: list[Exception | None] = []
        self.outputs: list[dict] = []
        self.prompts: list[str] = []
        self.generation_metadata: dict | None = None
        self.closed = False
        self.output: dict = {
            "answer": "The model used a dropout rate of 0.5.",
            "claims": [
                {
                    "text": "The model used a dropout rate of 0.5.",
                    "chunk_id": str(SAMPLE_CHUNK_ID),
                    "quote": SAMPLE_QUOTE,
                }
            ],
            "insufficient_evidence": False,
            "reason": None,
        }
        self.calls = 0

    def generate_structured(
        self,
        prompt: str,
        schema: dict,
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> dict:
        self.calls += 1
        self.prompts.append(prompt)
        if self.error_sequence:
            queued_error = self.error_sequence.pop(0)
            if queued_error is not None:
                raise queued_error
        elif self.error is not None:
            raise self.error
        if self.outputs:
            queued_output = self.outputs.pop(0)
            if self.generation_metadata is not None:
                output = _MetadataOutput(queued_output)
                output.generation_metadata = dict(self.generation_metadata)
                return output
            return queued_output
        if self.generation_metadata is not None:
            output = _MetadataOutput(self.output)
            output.generation_metadata = dict(self.generation_metadata)
            return output
        return self.output

    def close(self) -> None:
        self.closed = True


class FakeValidator:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.result: ValidationResult | None = None
        # Per-call overrides for repair tests (consumed in order).
        self.results: list[ValidationResult] = []
        self.retrieved_chunks: list[list[RetrievedChunk]] = []
        self.calls = 0

    def validate(
        self,
        model_output: dict,
        retrieved_chunks: list[RetrievedChunk],
    ) -> ValidationResult:
        self.calls += 1
        self.retrieved_chunks.append(list(retrieved_chunks))
        if self.error is not None:
            raise self.error
        if self.results:
            return self.results.pop(0)
        if self.result is not None:
            return self.result
        if not retrieved_chunks:
            return ValidationResult(
                answer_text="Insufficient evidence.",
                verification_status="insufficient",
                insufficient_evidence=True,
            )
        chunk = retrieved_chunks[0]
        return ValidationResult(
            answer_text="The model used a dropout rate of 0.5.",
            verification_status="verified",
            insufficient_evidence=False,
            claims=[
                ClaimResult(
                    text="The model used a dropout rate of 0.5.",
                    chunk_id=chunk.chunk_id,
                    verified=True,
                )
            ],
            citations=[
                ValidatedCitation(
                    chunk_id=chunk.chunk_id,
                    claim_index=0,
                    quote=SAMPLE_QUOTE,
                    support_status="verified",
                )
            ],
        )


class FakeBundle:
    def __init__(self, settings=None, manager=None) -> None:
        self.discovery = FakeDiscovery()
        self.ingestion = FakeIngestion(settings, manager)
        self.retriever = FakeRetriever()
        self.context_builder = FakeContextBuilder()
        self.generator = FakeGenerator()
        self.validator = FakeValidator()

    def app_services(self) -> AppServices:
        return AppServices(
            discovery=self.discovery,
            rag=RagServices(
                ingestion=self.ingestion,
                retriever=self.retriever,
                context_builder=self.context_builder,
                generator=self.generator,
                validator=self.validator,
            ),
        )


__all__ = [
    "FakeBundle",
    "FakeContextBuilder",
    "FakeDiscovery",
    "FakeGenerator",
    "FakeIngestion",
    "FakeRetriever",
    "FakeValidator",
    "IngestionError",
    "GenerationError",
    "SAMPLE_CHUNK_ID",
    "SAMPLE_QUOTE",
    "SAMPLE_TEXT",
    "sample_paper",
]
