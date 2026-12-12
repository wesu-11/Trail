"""Section-aware chunking.

Chunks never cross section boundaries, the abstract is kept as its own chunk(s),
and the reference list is excluded.  Splitting happens on sentence boundaries with
a configurable token overlap; an oversized sentence is split on word boundaries.
Chunk text is always an exact slice of the normalized document text so it can be
used verbatim for quote verification.
"""

from __future__ import annotations

import re

from rag.ingestion.config import IngestionConfig
from rag.ingestion.context import embedding_context_prefix
from rag.ingestion.tokens import TokenCounter, estimate_tokens
from rag.ingestion.types import ChunkSpan, SectionNode, StructuredDocument

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "et al.",
    "fig.",
    "figs.",
    "eq.",
    "eqs.",
    "sec.",
    "vs.",
    "cf.",
    "approx.",
    "ref.",
    "refs.",
    "no.",
    "vol.",
    "pp.",
    "dr.",
    "mr.",
    "mrs.",
    "prof.",
)


def _sentence_spans(text: str, base: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        prefix = text[start : match.start()].rstrip().lower()
        if any(prefix.endswith(abbreviation) for abbreviation in _ABBREVIATIONS):
            continue
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    result: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        while span_start < span_end and text[span_start].isspace():
            span_start += 1
        while span_end > span_start and text[span_end - 1].isspace():
            span_end -= 1
        if span_end > span_start:
            result.append((base + span_start, base + span_end))
    return result


def _word_spans(text: str, base: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"\S+", text):
        spans.append((base + match.start(), base + match.end()))
    return spans


class SectionAwareChunker:
    def __init__(
        self,
        config: IngestionConfig | None = None,
        *,
        token_counter: TokenCounter = estimate_tokens,
    ) -> None:
        self.config = config or IngestionConfig()
        self.token_counter = token_counter

    def chunk(
        self, document: StructuredDocument, *, title: str | None = None
    ) -> list[ChunkSpan]:
        chunks: list[ChunkSpan] = []
        for section in document.sections:
            if not self._include_section(section):
                continue
            span = self._section_span(document, section)
            if span is None:
                continue
            start, end = span
            section_text = document.text[start:end]
            if not section_text.strip():
                continue
            budget = self._content_budget(title, section.path)
            for chunk_start, chunk_end, flags in self._split(
                section_text, start, budget
            ):
                chunk_text = document.text[chunk_start:chunk_end]
                chunks.append(
                    ChunkSpan(
                        text=chunk_text,
                        char_start=chunk_start,
                        char_end=chunk_end,
                        page_start=document.page_for_offset(chunk_start),
                        page_end=document.page_for_offset(chunk_end - 1),
                        section_path=section.path,
                        section_level=section.level,
                        token_count=self.token_counter(chunk_text),
                        quality_flags=flags,
                    )
                )
        return chunks

    def _include_section(self, section: SectionNode) -> bool:
        if section.kind == "references":
            return False
        if section.kind == "acknowledgements":
            return self.config.keep_acknowledgements
        return section.kind in {"abstract", "body"}

    def _content_budget(self, title: str | None, section_path: str) -> int:
        prefix = embedding_context_prefix(
            self.config.embedding_input_policy, title, section_path
        )
        reserved = self.token_counter(prefix) if prefix else 0
        return max(1, self.config.chunk_max_tokens - reserved)

    @staticmethod
    def _section_span(
        document: StructuredDocument, section: SectionNode
    ) -> tuple[int, int] | None:
        body_blocks = [
            block
            for block in document.blocks[section.start + 1 : section.end]
            if block.block_type == "body" and block.section_path == section.path
        ]
        if not body_blocks:
            return None
        return body_blocks[0].char_start, body_blocks[-1].char_end

    def _split(
        self, text: str, base: int, max_tokens: int
    ) -> list[tuple[int, int, dict[str, object] | None]]:
        overlap_tokens = min(self.config.chunk_overlap_tokens, max(0, max_tokens - 1))
        sentences = _sentence_spans(text, base)

        def span_tokens(span: tuple[int, int]) -> int:
            return self.token_counter(text[span[0] - base : span[1] - base])

        pieces: list[tuple[int, int, dict[str, object] | None]] = []
        index = 0
        while index < len(sentences):
            if span_tokens(sentences[index]) > max_tokens:
                span = sentences[index]
                for piece_start, piece_end in self._hard_split(
                    text[span[0] - base : span[1] - base], span[0], max_tokens
                ):
                    pieces.append(
                        (piece_start, piece_end, {"oversized_sentence": True})
                    )
                index += 1
                continue

            end = index
            tokens = 0
            while end < len(sentences):
                candidate = span_tokens(sentences[end])
                if end > index and tokens + candidate > max_tokens:
                    break
                tokens += candidate
                end += 1
            pieces.append((sentences[index][0], sentences[end - 1][1], None))
            if end >= len(sentences):
                break

            next_index = end
            overlap = 0
            while next_index - 1 > index:
                candidate = span_tokens(sentences[next_index - 1])
                if overlap + candidate > overlap_tokens:
                    break
                overlap += candidate
                next_index -= 1
            index = next_index if next_index > index else end
        return pieces

    def _hard_split(
        self, text: str, base: int, max_tokens: int
    ) -> list[tuple[int, int]]:
        pieces: list[tuple[int, int]] = []
        current_start: int | None = None
        current_end = 0
        current_tokens = 0
        for word_start, word_end in _word_spans(text, base):
            word_tokens = self.token_counter(text[word_start - base : word_end - base])
            if word_tokens > max_tokens:
                if current_start is not None:
                    pieces.append((current_start, current_end))
                    current_start, current_tokens = None, 0
                pieces.extend(
                    self._split_long_word(text, base, word_start, word_end, max_tokens)
                )
                continue
            if current_start is not None and current_tokens + word_tokens > max_tokens:
                pieces.append((current_start, current_end))
                current_start, current_tokens = None, 0
            if current_start is None:
                current_start = word_start
            current_end = word_end
            current_tokens += word_tokens
        if current_start is not None:
            pieces.append((current_start, current_end))
        return pieces

    def _split_long_word(
        self,
        text: str,
        base: int,
        word_start: int,
        word_end: int,
        max_tokens: int,
    ) -> list[tuple[int, int]]:
        """Split a single oversized word by characters.

        Per-character counts never underestimate the joined token count, so each
        piece is guaranteed to stay within ``max_tokens``.
        """

        pieces: list[tuple[int, int]] = []
        piece_start = word_start
        tokens = 0
        for position in range(word_start, word_end):
            char_tokens = self.token_counter(text[position - base])
            if tokens + char_tokens > max_tokens and position > piece_start:
                pieces.append((piece_start, position))
                piece_start = position
                tokens = 0
            tokens += char_tokens
        if piece_start < word_end:
            pieces.append((piece_start, word_end))
        return pieces


__all__ = ["SectionAwareChunker"]
