"""Factory helpers to wire the ingestion pipeline from backend settings.

The backend resolves RAG services through ``RAG_SERVICES_FACTORY``.  The full
``rag.services`` composition is owned by the RAG integration workstream, so this
module only exposes the ingestion piece: ``build_pipeline(settings)``.  An
embedding provider can be injected once the embeddings module is available.
"""

from __future__ import annotations

from typing import Any

from rag.ingestion.arxiv import ArxivClient
from rag.ingestion.config import IngestionConfig
from rag.ingestion.download import PdfDownloader
from rag.ingestion.embedding import Embedder, resolve_embedder
from rag.ingestion.pipeline import TrailIngestionPipeline


def build_pipeline(
    settings: Any,
    *,
    embedder: Embedder | None = None,
) -> TrailIngestionPipeline:
    config = IngestionConfig.from_settings(settings)
    arxiv_client = ArxivClient(
        getattr(settings, "arxiv_base_url", "https://export.arxiv.org/api/query"),
        timeout_seconds=config.arxiv_timeout_seconds,
        max_retries=config.arxiv_max_retries,
    )
    downloader = PdfDownloader(
        timeout_seconds=config.download_timeout_seconds,
        max_bytes=config.download_max_bytes,
        max_retries=config.download_max_retries,
    )
    return TrailIngestionPipeline(
        config,
        embedder=resolve_embedder(settings, embedder),
        downloader=downloader,
        arxiv_client=arxiv_client,
    )


__all__ = ["build_pipeline"]
