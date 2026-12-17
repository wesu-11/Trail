"""Ingestion pipeline orchestration.

Stages: acquire (metadata + PDF), extract, structure/preprocess, chunk, embed.
Each stage is a replaceable collaborator so tests can use fixtures and fakes
without network access.  The pipeline is synchronous and deadline/cancellation
aware: checks run between stages, while streaming a download and between
embedding batches, so slow operations cannot silently overrun a deadline.

Embedding inputs are never truncated.  Chunks are sized so that the text plus the
optional title/section context plus the model's special tokens fit inside the
embedding model's maximum sequence length, and every input is verified before it
is sent to the embedder.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

from rag.ingestion.arxiv import ArxivClient
from rag.ingestion.chunking import SectionAwareChunker
from rag.ingestion.config import IngestionConfig
from rag.ingestion.context import build_embedding_input
from rag.ingestion.contracts import (
    ChunkDraft,
    IngestionError,
    IngestionRequest,
    IngestionResult,
)
from rag.ingestion.download import PdfDownloader
from rag.ingestion.embedding import Embedder, UnavailableEmbedder
from rag.ingestion.pdf import PdfExtractor
from rag.ingestion.structure import build_structured_document
from rag.ingestion.tokens import TokenCounter, estimate_tokens
from rag.ingestion.types import ChunkSpan, RawExtraction, StructuredDocument

logger = logging.getLogger("trail.ingestion")

_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PAGE_FAILURE_SUFFIX = "_extraction_failed"


def _stage_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _safe_pdf_name(external_id: str) -> str:
    cleaned = _UNSAFE_NAME_RE.sub("_", external_id).strip("._")
    return f"{cleaned or 'paper'}.pdf"


def _clean_title(title: str | None) -> str:
    return " ".join((title or "").split())


class TrailIngestionPipeline:
    def __init__(
        self,
        config: IngestionConfig | None = None,
        *,
        embedder: Embedder | None = None,
        downloader: PdfDownloader | None = None,
        arxiv_client: ArxivClient | None = None,
        extractor: PdfExtractor | None = None,
        chunker: SectionAwareChunker | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.config = config or IngestionConfig()
        self.embedder: Embedder = embedder or UnavailableEmbedder()
        self.downloader = downloader or PdfDownloader(
            timeout_seconds=self.config.download_timeout_seconds,
            max_bytes=self.config.download_max_bytes,
            max_retries=self.config.download_max_retries,
        )
        self.arxiv_client = arxiv_client
        self.extractor = extractor or PdfExtractor()
        # The exact tokenizer is the only safe default when the embedder
        # exposes one: the approximation underestimates WordPiece counts and
        # let chunks exceed the 256-token limit in production.
        if token_counter is None:
            counter = getattr(self.embedder, "count_tokens", None)
            token_counter = counter if callable(counter) else estimate_tokens
        self.token_counter = token_counter
        self.chunker = chunker or SectionAwareChunker(
            self.config, token_counter=token_counter
        )

    def process(self, request: IngestionRequest) -> IngestionResult:
        started = time.perf_counter()

        def check() -> None:
            request.raise_if_cancelled()
            if (
                request.deadline_seconds
                and time.perf_counter() - started > request.deadline_seconds
            ):
                raise IngestionError(
                    "Ingestion deadline exceeded.",
                    code="ingestion_timeout",
                    retryable=True,
                )

        check()
        self._check_normalization_version()
        self._check_embedding_limits()
        stage_started = time.perf_counter()
        pdf_url, title = self._resolve_source(request, check)
        destination = Path(request.data_dir) / _safe_pdf_name(request.external_id)
        downloaded = self.downloader.download(pdf_url, destination, check=check)
        logger.info(
            "ingestion stage paper_id=%s stage=download ms=%s",
            request.paper_id,
            _stage_ms(stage_started),
        )
        check()

        stage_started = time.perf_counter()
        extraction = self.extractor.extract(
            downloaded.path, max_pages=self.config.max_pages
        )
        logger.info(
            "ingestion stage paper_id=%s stage=extract ms=%s",
            request.paper_id,
            _stage_ms(stage_started),
        )
        self._check_partial_extraction(extraction)
        check()
        stage_started = time.perf_counter()
        document = build_structured_document(extraction, self.config)
        self._check_text(document)
        logger.info(
            "ingestion stage paper_id=%s stage=structure ms=%s",
            request.paper_id,
            _stage_ms(stage_started),
        )
        check()

        stage_started = time.perf_counter()
        chunks = self.chunker.chunk(document, title=title)
        logger.info(
            "ingestion stage paper_id=%s stage=chunk ms=%s chunks=%s",
            request.paper_id,
            _stage_ms(stage_started),
            len(chunks),
        )
        if not chunks:
            raise IngestionError(
                "No chunkable text found in PDF.",
                code="no_chunkable_text",
                details={"page_count": document.page_count},
            )
        check()

        stage_started = time.perf_counter()
        vectors = self._embed(chunks, title, check)
        logger.info(
            "ingestion stage paper_id=%s stage=embed ms=%s chunks=%s",
            request.paper_id,
            _stage_ms(stage_started),
            len(chunks),
        )
        check()

        drafts = [
            self._to_draft(index, chunk, vector, request)
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        return IngestionResult(
            storage_path=downloaded.path,
            content_hash=downloaded.content_hash,
            chunks=drafts,
            embedding_model=self.embedder.model_name,
            embedding_revision=self.embedder.revision,
            embedding_dim=self.embedder.dimension,
            embedding_normalized=self.embedder.normalized,
            index_version=self.embedder.index_version,
            chunking_version=self.config.chunking_version,
            page_count=document.page_count,
            references=list(document.references),
            warnings=list(document.warnings),
            processing_time_ms=int((time.perf_counter() - started) * 1000),
            parser_name=document.parser_name,
            parser_version=document.parser_version,
        )

    def _resolve_source(
        self, request: IngestionRequest, check: Callable[[], None]
    ) -> tuple[str, str]:
        pdf_url = (request.pdf_url or "").strip()
        title = _clean_title(request.title)
        if pdf_url and title:
            return pdf_url, title
        metadata = None
        if self.arxiv_client is not None:
            metadata = self.arxiv_client.fetch_metadata(request.external_id)
            check()
        if not pdf_url and metadata is not None and metadata.pdf_url:
            pdf_url = metadata.pdf_url
        if not title and metadata is not None:
            title = _clean_title(metadata.title)
        if not pdf_url:
            raise IngestionError(
                "No PDF URL is available for this paper.",
                code="missing_pdf_url",
                retryable=False,
                details={"external_id": request.external_id},
            )
        return pdf_url, title or request.external_id

    def _check_normalization_version(self) -> None:
        if self.config.text_normalization_version != "v1":
            raise IngestionError(
                "Unsupported text normalization version.",
                code="unsupported_normalization_version",
                details={"version": self.config.text_normalization_version},
            )

    def _check_embedding_limits(self) -> None:
        available = self.embedder.max_tokens - self.config.special_tokens
        if self.config.chunk_max_tokens > available:
            raise IngestionError(
                "The configured chunk size exceeds the embedding model limit.",
                code="chunk_size_exceeds_embedding_limit",
                details={
                    "chunk_max_tokens": self.config.chunk_max_tokens,
                    "available_tokens": available,
                    "embedding_max_tokens": self.embedder.max_tokens,
                    "special_tokens": self.config.special_tokens,
                },
            )

    @staticmethod
    def _check_partial_extraction(extraction: RawExtraction) -> None:
        failed = [
            warning
            for warning in extraction.warnings
            if warning.endswith(_PAGE_FAILURE_SUFFIX)
        ]
        if failed:
            raise IngestionError(
                "Some PDF pages could not be extracted.",
                code="partial_extraction",
                retryable=False,
                details={"pages": failed},
            )

    def _check_text(self, document: StructuredDocument) -> None:
        extracted = len(document.text.strip())
        if extracted == 0:
            raise IngestionError(
                "No extractable text found in PDF.",
                code="no_extractable_text",
                details={"page_count": document.page_count},
            )
        if extracted < self.config.min_body_chars:
            raise IngestionError(
                "Very little text could be extracted from the PDF.",
                code="low_extractable_text",
                details={
                    "extracted_chars": extracted,
                    "minimum_chars": self.config.min_body_chars,
                },
            )

    def _embedding_input(self, chunk: ChunkSpan, title: str) -> str:
        return build_embedding_input(
            chunk.text,
            policy=self.config.embedding_input_policy,
            title=title,
            section_path=chunk.section_path,
        )

    def _count_input_tokens(self, text: str) -> int:
        """Exact sequence length, special tokens included when possible."""

        counter = getattr(self.embedder, "count_input_tokens", None)
        if callable(counter):
            return int(counter(text))
        return self.token_counter(text) + self.config.special_tokens

    def _embed(
        self,
        chunks: list[ChunkSpan],
        title: str,
        check: Callable[[], None],
    ) -> list[list[float]]:
        texts = [self._embedding_input(chunk, title) for chunk in chunks]
        limit = self.embedder.max_tokens
        # Final gate before any embedding work: every input is measured the
        # way the model will see it (context + text + special tokens) and
        # rejected, never truncated.
        counts = [self._count_input_tokens(text) for text in texts]
        for index, (chunk, counted) in enumerate(zip(chunks, counts, strict=True)):
            if counted > limit:
                raise IngestionError(
                    "An embedding input exceeds the model's maximum length.",
                    code="embedding_input_too_long",
                    details={
                        "chunk_index": index,
                        "section_path": chunk.section_path,
                        "tokens": counted,
                        "max_tokens": limit,
                    },
                )

        batch_size = self.config.embedding_batch_size
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            check()
            batch = texts[start : start + batch_size]
            # Re-check the exact batch about to be handed to the provider.
            for offset, counted in enumerate(counts[start : start + batch_size]):
                if counted > limit:
                    raise IngestionError(
                        "An embedding input exceeds the model's maximum length.",
                        code="embedding_input_too_long",
                        details={
                            "chunk_index": start + offset,
                            "tokens": counted,
                            "max_tokens": limit,
                        },
                    )
            try:
                batch_vectors = self.embedder.embed_documents(batch)
            except IngestionError:
                raise
            except Exception as exc:  # noqa: BLE001 - provider errors become pipeline errors
                raise IngestionError(
                    "Embedding the chunks failed.",
                    code="embedding_failed",
                    retryable=True,
                    details={"cause": type(exc).__name__},
                ) from exc
            if len(batch_vectors) != len(batch):
                raise IngestionError(
                    "The embedding provider returned the wrong number of vectors.",
                    code="embedding_failed",
                    details={"expected": len(batch), "actual": len(batch_vectors)},
                )
            for vector in batch_vectors:
                if len(vector) != self.embedder.dimension:
                    raise IngestionError(
                        "An embedding has the wrong dimension.",
                        code="embedding_dimension_mismatch",
                        details={
                            "expected": self.embedder.dimension,
                            "actual": len(vector),
                        },
                    )
            vectors.extend(batch_vectors)
        return vectors

    def _to_draft(
        self,
        index: int,
        chunk: ChunkSpan,
        vector: list[float],
        request: IngestionRequest,
    ) -> ChunkDraft:
        return ChunkDraft(
            chunk_index=index,
            text=chunk.text,
            embedding=list(vector),
            section_path=chunk.section_path,
            section_level=chunk.section_level,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            token_count=chunk.token_count,
            quality_flags=chunk.quality_flags,
            metadata={
                "embedding_input_policy": self.config.embedding_input_policy,
                "paper_id": str(request.paper_id),
                "document_id": str(request.document_id),
                "external_id": request.external_id,
            },
        )


__all__ = ["TrailIngestionPipeline"]
