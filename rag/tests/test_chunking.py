from __future__ import annotations

from rag.ingestion.chunking import SectionAwareChunker
from rag.ingestion.config import IngestionConfig
from rag.ingestion.context import embedding_context_prefix
from rag.ingestion.tokens import estimate_tokens
from rag.ingestion.types import SectionNode, StructuredDocument, TextBlock


def _document(
    sections: list[tuple[str, str, list[str]]],
) -> StructuredDocument:
    """Build a StructuredDocument from (kind, title, paragraphs) tuples."""

    blocks: list[TextBlock] = []
    nodes: list[SectionNode] = []
    text = ""
    for kind, title, paragraphs in sections:
        start = len(blocks)
        if text:
            text += "\n"
        heading_start = len(text)
        text += title
        blocks.append(
            TextBlock(
                text=title,
                page=1,
                char_start=heading_start,
                char_end=len(text),
                block_type="heading",
                section_path=title,
                section_level=1,
            )
        )
        for paragraph in paragraphs:
            start_offset = len(text) + 1
            text += "\n" + paragraph
            blocks.append(
                TextBlock(
                    text=paragraph,
                    page=1,
                    char_start=start_offset,
                    char_end=len(text),
                    block_type="reference" if kind == "references" else "body",
                    section_path=title,
                    section_level=1,
                )
            )
        nodes.append(
            SectionNode(
                title=title,
                level=1,
                path=title,
                kind=kind,
                start=start,
                end=len(blocks),
            )
        )
    return StructuredDocument(
        text=text,
        blocks=blocks,
        sections=nodes,
        abstract=None,
        references=[],
        page_count=1,
        parser_name="test",
        parser_version="1",
    )


def _sentence(index: int) -> str:
    return f"Sentence number {index} describes a small part of the method."


def test_chunks_never_cross_sections() -> None:
    document = _document(
        [
            ("body", "1 First", [" ".join(_sentence(i) for i in range(6))]),
            ("body", "2 Second", [" ".join(_sentence(i) for i in range(6, 12))]),
        ]
    )
    chunks = SectionAwareChunker(
        IngestionConfig(chunk_max_tokens=30, chunk_overlap_tokens=5)
    ).chunk(document)
    assert {chunk.section_path for chunk in chunks} == {"1 First", "2 Second"}
    for chunk in chunks:
        assert not ("First" in chunk.text and "Second" in chunk.text)


def test_chunk_text_is_an_exact_document_slice() -> None:
    document = _document(
        [("body", "1 Intro", [" ".join(_sentence(i) for i in range(8))])]
    )
    chunks = SectionAwareChunker(
        IngestionConfig(chunk_max_tokens=25, chunk_overlap_tokens=5)
    ).chunk(document)
    assert chunks
    for chunk in chunks:
        assert document.text[chunk.char_start : chunk.char_end] == chunk.text


def test_chunks_respect_the_token_limit() -> None:
    document = _document(
        [("body", "1 Intro", [" ".join(_sentence(i) for i in range(30))])]
    )
    config = IngestionConfig(chunk_max_tokens=20, chunk_overlap_tokens=2)
    chunks = SectionAwareChunker(config).chunk(document)
    assert chunks
    assert all(chunk.token_count <= 20 for chunk in chunks)


def test_consecutive_chunks_overlap() -> None:
    document = _document(
        [("body", "1 Intro", [" ".join(_sentence(i) for i in range(30))])]
    )
    config = IngestionConfig(chunk_max_tokens=40, chunk_overlap_tokens=20)
    chunks = SectionAwareChunker(config).chunk(document)
    assert len(chunks) >= 3
    overlapping = sum(
        1
        for first, second in zip(chunks, chunks[1:], strict=False)
        if second.char_start < first.char_end
    )
    assert overlapping >= 1


def test_abstract_is_its_own_chunk_and_references_are_excluded() -> None:
    abstract_text = "This abstract summarizes the paper in a few clear sentences."
    document = _document(
        [
            ("abstract", "Abstract", [abstract_text]),
            ("body", "1 Intro", ["Introduction body text with enough words."]),
            ("references", "References", ["[1] A. Author. A cited paper. 2020."]),
        ]
    )
    chunks = SectionAwareChunker().chunk(document)
    abstract_chunks = [chunk for chunk in chunks if chunk.section_path == "Abstract"]
    assert len(abstract_chunks) == 1
    assert abstract_chunks[0].text == abstract_text
    assert all(chunk.section_path != "References" for chunk in chunks)
    assert all("[1] A. Author" not in chunk.text for chunk in chunks)


def test_oversized_sentence_is_hard_split_and_flagged() -> None:
    words = " ".join(f"word{index}" for index in range(120))
    document = _document([("body", "1 Intro", [words])])
    chunks = SectionAwareChunker(
        IngestionConfig(chunk_max_tokens=20, chunk_overlap_tokens=2)
    ).chunk(document)
    assert len(chunks) > 1
    assert all(chunk.token_count <= 20 for chunk in chunks)
    assert all(chunk.quality_flags == {"oversized_sentence": True} for chunk in chunks)


def test_chunking_is_deterministic() -> None:
    document = _document(
        [("body", "1 Intro", [" ".join(_sentence(i) for i in range(12))])]
    )
    chunker = SectionAwareChunker(
        IngestionConfig(chunk_max_tokens=25, chunk_overlap_tokens=5)
    )
    assert chunker.chunk(document) == chunker.chunk(document)


def test_page_spans_follow_block_pages() -> None:
    document = _document([("body", "1 Intro", ["One two three four five six."])])
    document.blocks[1].page = 2
    chunks = SectionAwareChunker().chunk(document)
    assert chunks[0].page_start == 2
    assert chunks[0].page_end == 2


def test_default_chunk_budget_reserves_special_tokens() -> None:
    assert IngestionConfig().chunk_max_tokens == 254


def test_oversized_word_is_split_without_losing_characters() -> None:
    word = "x" * 400
    document = _document([("body", "1 Intro", [word])])
    chunks = SectionAwareChunker(
        IngestionConfig(chunk_max_tokens=20, chunk_overlap_tokens=2)
    ).chunk(document)
    assert len(chunks) > 1
    assert "".join(chunk.text for chunk in chunks) == word
    assert all(chunk.token_count <= 20 for chunk in chunks)


# -- exact tokenizer accounting -------------------------------------------
#
# The default counter is an approximation that underestimates WordPiece counts
# for math, citations and hyphenated compounds.  These tests use deterministic
# counters that behave like an exact tokenizer to prove the chunker honors the
# injected counter instead of the heuristic.


def _wordpiece_like(text: str) -> int:
    """Deterministic counter that over-counts relative to the heuristic."""

    return estimate_tokens(text) * 2 + 1


def _char_counter(text: str) -> int:
    return len(text)


def test_exact_counter_is_used_instead_of_the_heuristic() -> None:
    document = _document(
        [("body", "1 Intro", [" ".join(_sentence(i) for i in range(40))])]
    )
    config = IngestionConfig(chunk_max_tokens=60, chunk_overlap_tokens=2)

    approximate = SectionAwareChunker(config).chunk(document)
    # The heuristic thinks these chunks fit...
    assert all(chunk.token_count <= 60 for chunk in approximate)
    # ...but under the exact counter they do not.
    assert any(_wordpiece_like(chunk.text) > 60 for chunk in approximate)

    exact = SectionAwareChunker(config, token_counter=_wordpiece_like).chunk(document)
    assert exact
    assert all(_wordpiece_like(chunk.text) <= 60 for chunk in exact)


def test_joined_sentences_are_counted_exactly() -> None:
    """Counting sentences separately misses tokens created at the join."""

    def boundary_counter(text: str) -> int:
        return len(text.split()) + text.count(". ")

    document = _document(
        [("body", "1 Intro", [" ".join(_sentence(i) for i in range(30))])]
    )
    config = IngestionConfig(chunk_max_tokens=40, chunk_overlap_tokens=0)
    chunks = SectionAwareChunker(config, token_counter=boundary_counter).chunk(document)
    assert chunks
    assert all(boundary_counter(chunk.text) <= 40 for chunk in chunks)


def test_section_context_is_included_in_the_token_budget() -> None:
    document = _document(
        [
            (
                "body",
                "4 Why Self-Attention Is Used Instead Of Recurrence",
                [" ".join(_sentence(i) for i in range(20))],
            )
        ]
    )
    config = IngestionConfig(
        chunk_max_tokens=120,
        chunk_overlap_tokens=0,
        embedding_input_policy="section-context",
    )
    chunks = SectionAwareChunker(config, token_counter=_char_counter).chunk(
        document, title="Attention Is All You Need"
    )
    assert chunks
    for chunk in chunks:
        embedding_input = (
            embedding_context_prefix(
                "section-context",
                "Attention Is All You Need",
                chunk.section_path,
            )
            + chunk.text
        )
        assert _char_counter(embedding_input) <= 120


def test_longer_section_context_shrinks_chunks() -> None:
    short = _document(
        [("body", "1 Intro", [" ".join(_sentence(i) for i in range(10))])]
    )
    long = _document([("body", "1 Intro", [" ".join(_sentence(i) for i in range(10))])])
    config = IngestionConfig(
        chunk_max_tokens=60,
        chunk_overlap_tokens=0,
        embedding_input_policy="section-context",
    )
    short_chunks = SectionAwareChunker(config, token_counter=_char_counter).chunk(
        short, title="T"
    )
    long_chunks = SectionAwareChunker(config, token_counter=_char_counter).chunk(
        long, title="T" * 40
    )
    assert max(len(chunk.text) for chunk in long_chunks) < max(
        len(chunk.text) for chunk in short_chunks
    )


def test_long_word_is_split_with_exact_counter() -> None:
    word = "x" * 400
    document = _document([("body", "1 Intro", [word])])
    chunks = SectionAwareChunker(
        IngestionConfig(chunk_max_tokens=20, chunk_overlap_tokens=0),
        token_counter=_char_counter,
    ).chunk(document)
    assert len(chunks) > 1
    assert "".join(chunk.text for chunk in chunks) == word
    assert all(_char_counter(chunk.text) <= 20 for chunk in chunks)
