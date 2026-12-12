"""Embedding seam for ingestion.

Embedding generation is owned by a separate module.  Ingestion only depends on a
small protocol so it can attach vectors to chunk drafts and record the embedding
metadata required by the ``IngestionResult`` contract.  Tests use a deterministic
fake; the default implementation fails clearly until an embedding provider is
wired in.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from rag.ingestion.config import MINILM_MAX_SEQUENCE_LENGTH
from rag.ingestion.contracts import IngestionError


@runtime_checkable
class Embedder(Protocol):
    model_name: str
    revision: str
    dimension: int
    normalized: bool
    index_version: str
    max_tokens: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class UnavailableEmbedder:
    """Placeholder used when no embedding provider has been configured.

    Metadata is taken from the backend settings so the pipeline reports the same
    model, revision, dimension, normalization and index version the rest of the
    system uses, even before a real embedding provider is wired in.
    """

    model_name = "all-MiniLM-L6-v2"
    revision = "unknown"
    dimension = 384
    normalized = True
    index_version = "minilm-l6-v2__rev-unknown__dim384__norm-true"
    max_tokens = MINILM_MAX_SEQUENCE_LENGTH

    @classmethod
    def from_settings(cls, settings: Any) -> UnavailableEmbedder:
        embedder = cls()
        embedder.model_name = getattr(settings, "embedding_model", cls.model_name)
        embedder.revision = getattr(settings, "embedding_revision", cls.revision)
        embedder.dimension = getattr(settings, "embedding_dim", cls.dimension)
        embedder.normalized = getattr(settings, "embedding_normalized", cls.normalized)
        embedder.index_version = (
            getattr(settings, "index_version", None) or cls.index_version
        )
        return embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise IngestionError(
            "No embedding provider is configured for ingestion.",
            code="embedding_unavailable",
            retryable=False,
        )


def resolve_embedder(settings: Any, embedder: Embedder | None) -> Embedder:
    if embedder is not None:
        return embedder
    factory_path = getattr(settings, "embedder_factory", None)
    if callable(factory_path):
        return factory_path(settings)
    return UnavailableEmbedder.from_settings(settings)


__all__ = ["Embedder", "UnavailableEmbedder", "resolve_embedder"]
