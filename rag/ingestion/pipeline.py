"""Ingestion pipeline orchestration.

Stages: acquire (metadata + PDF), extract, structure/preprocess, chunk, embed.
Each stage is a replaceable collaborator so tests can use fixtures and fakes
without network access.  The pipeline is synchronous and deadline/cancellation
aware, matching the backend's synchronous ingestion contract.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from pathlib import Path

from rag.ingestion.arxiv import ArxivClient
from rag.ingestion.chunking import SectionAwareChunker
from rag.ingestion.config import IngestionConfig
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
from rag.ingestion.types import ChunkSpan, StructuredDocument

_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_pdf_name(external_id: str) -> str:
    cleaned = _UNSAFE_NAME_RE.sub("_", external_id).strip("._")
    return f"{cleaned or 'paper'}.pdf"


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
        self.chunker = chunker or SectionAwareChunker(self.config)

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
        pdf_url = self._resolve_pdf_url(request, check)
        destination = Path(request.data_dir) / _safe_pdf_name(request.external_id)
        downloaded = self.downloader.download(pdf_url, destination)
        check()

        extraction = self.extractor.extract(
            downloaded.path, max_pages=self.config.max_pages
        )
        check()
        document = build_structured_document(extraction, self.config)
        self._check_text(document)
        check()

        chunks = self.chunker.chunk(document)
        if not chunks:
            raise IngestionError(
                "No chunkable text found in PDF.",
                code="no_extractable_text",
                details={"page_count": document.page_count},
            )
        check()

        vectors = self._embed(chunks)
        check()

        drafts = [
            self._to_draft(index, chunk, vector)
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

    def _resolve_pdf_url(
        self, request: IngestionRequest, check: Callable[[], None]
    ) -> str:
        pdf_url = (request.pdf_url or "").strip()
        if pdf_url:
            return pdf_url
        if self.arxiv_client is None:
            raise IngestionError(
                "No PDF URL is available for this paper.",
                code="missing_pdf_url",
                retryable=False,
            )
        metadata = self.arxiv_client.fetch_metadata(request.external_id)
        check()
        if metadata is None or not metadata.pdf_url:
            raise IngestionError(
                "No PDF is available from arXiv for this paper.",
                code="missing_pdf_url",
                retryable=False,
                details={"external_id": request.external_id},
            )
        return metadata.pdf_url

    def _check_normalization_version(self) -> None:
        if self.config.text_normalization_version != "v1":
            raise IngestionError(
                "Unsupported text normalization version.",
                code="unsupported_normalization_version",
                details={"version": self.config.text_normalization_version},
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

    def _embedding_input(self, chunk: ChunkSpan) -> str:
        policy = self.config.embedding_input_policy
        if policy == "section-context" and chunk.section_path:
            return f"{chunk.section_path}\n{chunk.text}"
        return chunk.text

    def _embed(self, chunks: list[ChunkSpan]) -> list[list[float]]:
        texts = [self._embedding_input(chunk) for chunk in chunks]
        try:
            vectors = self.embedder.embed_documents(texts)
        except IngestionError:
            raise
        except Exception as exc:  # noqa: BLE001 - provider errors become pipeline errors
            raise IngestionError(
                "Embedding the chunks failed.",
                code="embedding_failed",
                retryable=True,
                details={"cause": type(exc).__name__},
            ) from exc
        if len(vectors) != len(texts):
            raise IngestionError(
                "The embedding provider returned the wrong number of vectors.",
                code="embedding_failed",
                details={"expected": len(texts), "actual": len(vectors)},
            )
        for vector in vectors:
            if len(vector) != self.embedder.dimension:
                raise IngestionError(
                    "An embedding has the wrong dimension.",
                    code="embedding_dimension_mismatch",
                    details={
                        "expected": self.embedder.dimension,
                        "actual": len(vector),
                    },
                )
        return vectors

    def _to_draft(
        self, index: int, chunk: ChunkSpan, vector: list[float]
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
            },
        )


__all__ = ["TrailIngestionPipeline"]
