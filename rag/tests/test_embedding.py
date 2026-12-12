from __future__ import annotations

from types import SimpleNamespace

import pytest

from rag.ingestion.contracts import IngestionError
from rag.ingestion.embedding import UnavailableEmbedder, resolve_embedder


def test_unavailable_embedder_reports_settings_metadata() -> None:
    settings = SimpleNamespace(
        embedding_model="all-MiniLM-L6-v2",
        embedding_revision="revision-123",
        embedding_dim=384,
        embedding_normalized=False,
        index_version="custom-index-version",
    )
    embedder = UnavailableEmbedder.from_settings(settings)
    assert embedder.model_name == "all-MiniLM-L6-v2"
    assert embedder.revision == "revision-123"
    assert embedder.dimension == 384
    assert embedder.normalized is False
    assert embedder.index_version == "custom-index-version"
    assert embedder.max_tokens == 256


def test_resolve_embedder_prefers_explicit_instance(fake_embedder) -> None:
    settings = SimpleNamespace()
    assert resolve_embedder(settings, fake_embedder) is fake_embedder


def test_unavailable_embedder_fails_when_used() -> None:
    with pytest.raises(IngestionError) as excinfo:
        UnavailableEmbedder().embed_documents(["text"])
    assert excinfo.value.code == "embedding_unavailable"
