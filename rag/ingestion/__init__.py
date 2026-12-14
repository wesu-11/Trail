"""Trail ingestion: arXiv PDF acquisition, extraction, structuring and chunking."""

from rag.ingestion.chunking import SectionAwareChunker
from rag.ingestion.config import IngestionConfig
from rag.ingestion.contracts import (
    ChunkDraft,
    IngestionError,
    IngestionRequest,
    IngestionResult,
)
from rag.ingestion.embedding import Embedder, UnavailableEmbedder
from rag.ingestion.factory import build_pipeline
from rag.ingestion.pipeline import TrailIngestionPipeline

__all__ = [
    "ChunkDraft",
    "Embedder",
    "IngestionConfig",
    "IngestionError",
    "IngestionRequest",
    "IngestionResult",
    "SectionAwareChunker",
    "TrailIngestionPipeline",
    "UnavailableEmbedder",
    "build_pipeline",
]
