from __future__ import annotations

import hashlib

import pytest


class FakeEmbedder:
    model_name = "all-MiniLM-L6-v2"
    revision = "test-revision"
    normalized = True
    index_version = "minilm-l6-v2__rev-test-revision__dim384__norm-true__chunk-v1"
    max_tokens = 256

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []
        self.fail = False
        self.vector_count_override: int | None = None
        self.vector_dim_override: int | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedding backend exploded")
        self.calls.append(list(texts))
        count = (
            self.vector_count_override
            if self.vector_count_override is not None
            else len(texts)
        )
        dimension = (
            self.vector_dim_override
            if self.vector_dim_override is not None
            else self.dimension
        )
        vectors = []
        for text in texts[:count]:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append(
                [digest[index % len(digest)] / 255.0 for index in range(dimension)]
            )
        return vectors


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
