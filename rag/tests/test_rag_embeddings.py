"""Tests for the shared MiniLM embedding provider.

These load the real ``all-MiniLM-L6-v2`` model on CPU.  They are skipped when
sentence-transformers or the model weights are unavailable so the rest of the
suite stays runnable offline.
"""

from __future__ import annotations

import pickle

import pytest
from app.interfaces import IngestionError, RetrievalError

from rag.embeddings import MiniLMEmbedder

pytest.importorskip("sentence_transformers")


@pytest.fixture(scope="module")
def embedder() -> MiniLMEmbedder:
    instance = MiniLMEmbedder(index_version="test-index")
    try:
        _ = instance.model  # trigger the lazy load once
    except Exception as exc:  # noqa: BLE001 - offline/model errors skip the tests
        pytest.skip(f"all-MiniLM-L6-v2 is unavailable: {exc}")
    return instance


def test_embeddings_are_384_dimensional_and_normalized(embedder):
    vector = embedder.embed_query("What dropout rate was used?")
    assert len(vector) == 384
    norm = sum(value * value for value in vector) ** 0.5
    assert abs(norm - 1.0) < 1e-3


def test_query_and_document_embeddings_are_consistent(embedder):
    text = "We use a dropout rate of 0.5 in every layer."
    query = embedder.embed_query(text)
    document = embedder.embed_documents([text])[0]
    assert query == pytest.approx(document, abs=1e-6)


def test_different_texts_embed_differently(embedder):
    first = embedder.embed_query("dropout rate")
    second = embedder.embed_query("learning rate")
    assert first != second


def test_documents_keep_input_order_and_count(embedder):
    texts = ["first passage", "second passage", "third passage"]
    vectors = embedder.embed_documents(texts)
    assert len(vectors) == len(texts)
    assert vectors[0] == pytest.approx(embedder.embed_query("first passage"), abs=1e-6)
    assert vectors[2] == pytest.approx(embedder.embed_query("third passage"), abs=1e-6)


def test_empty_document_batch_returns_empty(embedder):
    assert embedder.embed_documents([]) == []


def test_oversized_document_input_is_rejected_not_truncated(embedder):
    with pytest.raises(IngestionError) as excinfo:
        embedder.embed_documents(["word " * 400])
    assert excinfo.value.code == "embedding_input_too_long"


def test_oversized_query_input_is_rejected_not_truncated(embedder):
    with pytest.raises(RetrievalError) as excinfo:
        embedder.embed_query("word " * 400)
    assert excinfo.value.code == "embedding_input_too_long"


def test_embedder_is_picklable_and_drops_the_loaded_model(embedder):
    restored = pickle.loads(pickle.dumps(embedder))
    assert restored._model is None
    assert restored.model_name == embedder.model_name
    assert restored.revision == embedder.revision
    assert restored.dimension == embedder.dimension
    assert restored.normalized == embedder.normalized
    assert restored.index_version == embedder.index_version
    # Lazily reloads in the unpickled instance.
    assert len(restored.embed_query("reload works")) == 384


def test_default_revision_is_pinned():
    from rag.embeddings import MINILM_MODEL_REVISION

    assert MiniLMEmbedder().revision == MINILM_MODEL_REVISION
    assert len(MINILM_MODEL_REVISION) == 40


def test_unpinned_revision_is_rejected_before_loading():
    from app.interfaces import IngestionError

    embedder = MiniLMEmbedder(revision="unknown")
    with pytest.raises(IngestionError) as excinfo:
        _ = embedder.model
    assert excinfo.value.code == "embedding_revision_unset"


def test_count_tokens_matches_the_real_tokenizer(embedder):
    text = "Attention is all you need: 6 layers, 8 heads and d_model = 512."
    tokenizer = embedder.model.tokenizer
    expected = len(tokenizer(text, add_special_tokens=False)["input_ids"])
    assert embedder.count_tokens(text) == expected


def test_count_tokens_excludes_special_tokens(embedder):
    text = "We use a dropout rate of 0.5 in every layer."
    tokenizer = embedder.model.tokenizer
    with_specials = len(tokenizer(text, add_special_tokens=True)["input_ids"])
    assert embedder.count_tokens(text) + 2 == with_specials


def test_count_tokens_handles_math_and_hyphens(embedder):
    text = "softmax(QK^T/sqrt(d_k))V state-of-the-art 1e-4 [38]"
    tokenizer = embedder.model.tokenizer
    assert embedder.count_tokens(text) == len(
        tokenizer(text, add_special_tokens=False)["input_ids"]
    )
