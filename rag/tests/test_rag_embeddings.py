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


def test_258_token_document_input_is_rejected_not_truncated(embedder):
    # 256 word tokens + [CLS]/[SEP] = the reported 258-token failure shape.
    text = "word " * 256
    assert embedder.count_input_tokens(text) == 258

    with pytest.raises(IngestionError) as excinfo:
        embedder.embed_documents([text])

    assert excinfo.value.code == "embedding_input_too_long"
    assert excinfo.value.details["tokens"] == 258
    assert excinfo.value.details["max_tokens"] == 256
    assert excinfo.value.details["input"] == "chunk"
    assert excinfo.value.details["index"] == 0


def test_258_token_query_is_rejected_not_truncated(embedder):
    with pytest.raises(RetrievalError) as excinfo:
        embedder.embed_query("word " * 256)

    assert excinfo.value.code == "embedding_input_too_long"
    assert excinfo.value.details["tokens"] == 258
    assert excinfo.value.details["input"] == "query"


def test_exactly_256_token_inputs_are_accepted(embedder):
    # 254 word tokens + 2 special tokens sits exactly at the model limit.
    text = "word " * 254
    assert embedder.count_input_tokens(text) == 256

    assert len(embedder.embed_documents([text])[0]) == 384
    assert len(embedder.embed_query(text)) == 384
    with pytest.raises(IngestionError):
        embedder.embed_documents(["word " * 255])  # 257 including specials


def test_count_input_tokens_includes_special_tokens(embedder):
    text = "We use a dropout rate of 0.5 in every layer."
    tokenizer = embedder.model.tokenizer
    expected = len(tokenizer(text, add_special_tokens=True)["input_ids"])
    assert embedder.count_input_tokens(text) == expected
    assert embedder.count_input_tokens(text) == embedder.count_tokens(text) + 2


def test_real_chunks_never_exceed_the_model_limit(embedder):
    from rag.ingestion.chunking import SectionAwareChunker
    from rag.ingestion.config import IngestionConfig
    from rag.ingestion.context import build_embedding_input
    from rag.ingestion.types import SectionNode, StructuredDocument, TextBlock

    title = "Attention Is All You Need"
    body = (
        "The attention mechanism computes softmax(QK^T/sqrt(d_k))V with "
        "state-of-the-art results [38], 1e-4 regularization and "
        "supercalifragilisticexpialidocious-ish hyphenated-compounds. "
    ) * 40
    section_title = "3 Multi-Head Attention And Why It Matters"
    text = f"{section_title}\n{body}"
    document = StructuredDocument(
        text=text,
        blocks=[
            TextBlock(
                text=section_title,
                page=1,
                char_start=0,
                char_end=len(section_title),
                block_type="heading",
                section_path=section_title,
                section_level=1,
            ),
            TextBlock(
                text=body,
                page=1,
                char_start=len(section_title) + 1,
                char_end=len(text),
                block_type="body",
                section_path=section_title,
                section_level=1,
            ),
        ],
        sections=[
            SectionNode(
                title=section_title,
                level=1,
                path=section_title,
                kind="body",
                start=0,
                end=2,
            )
        ],
        abstract=None,
        references=[],
        page_count=1,
        parser_name="test",
        parser_version="1",
    )
    config = IngestionConfig(embedding_input_policy="section-context")
    chunks = SectionAwareChunker(config, token_counter=embedder.count_tokens).chunk(
        document, title=title
    )

    assert chunks
    assert len(chunks) > 1
    for chunk in chunks:
        embedding_input = build_embedding_input(
            chunk.text,
            policy=config.embedding_input_policy,
            title=title,
            section_path=chunk.section_path,
        )
        assert embedder.count_input_tokens(embedding_input) <= embedder.max_tokens


def test_count_tokens_handles_math_and_hyphens(embedder):
    text = "softmax(QK^T/sqrt(d_k))V state-of-the-art 1e-4 [38]"
    tokenizer = embedder.model.tokenizer
    assert embedder.count_tokens(text) == len(
        tokenizer(text, add_special_tokens=False)["input_ids"]
    )
