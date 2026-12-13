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
from rag.ingestion.contracts import IngestionError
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
            prefix = embedding_context_prefix(
                self.config.embedding_input_policy, title, section.path
            )
            budget = self._content_budget(title, section.path)
            for chunk_start, chunk_end, flags in self._split(
                section_text, start, budget
            ):
                for final_start, final_end, final_flags in self._fit(
                    document.text, chunk_start, chunk_end, flags, prefix, budget
                ):
                    chunk_text = document.text[final_start:final_end]
                    chunks.append(
                        ChunkSpan(
                            text=chunk_text,
                            char_start=final_start,
                            char_end=final_end,
                            page_start=document.page_for_offset(final_start),
                            page_end=document.page_for_offset(final_end - 1),
                            section_path=section.path,
                            section_level=section.level,
                            token_count=self.token_counter(chunk_text),
                            quality_flags=final_flags,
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
            while end < len(sentences):
                # Count the joined slice: summing per-sentence counts misses
                # tokens created by subword merges across sentence boundaries.
                if (
                    end > index
                    and span_tokens((sentences[index][0], sentences[end][1]))
                    > max_tokens
                ):
                    break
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

    def _fit(
        self,
        document_text: str,
        start: int,
        end: int,
        flags: dict[str, object] | None,
        prefix: str,
        budget: int,
    ):
        """Guarantee every emitted chunk fits the embedding limit.

        The exact check includes the section context prefix, so context and
        text are measured together.  A piece that still exceeds the limit is
        hard-split on word (then character) boundaries; every emitted span is a
        slice of the document so no text is dropped or truncated.
        """

        limit = self.config.chunk_max_tokens

        def fits(piece_start: int, piece_end: int) -> bool:
            return (
                self.token_counter(prefix + document_text[piece_start:piece_end])
                <= limit
            )

        pending = [(start, end, flags)]
        while pending:
            piece_start, piece_end, piece_flags = pending.pop(0)
            if fits(piece_start, piece_end):
                yield piece_start, piece_end, piece_flags
                continue
            pieces = self._hard_split(
                document_text[piece_start:piece_end], piece_start, budget
            )
            if len(pieces) == 1 and pieces[0] == (piece_start, piece_end):
                raise IngestionError(
                    "The embedding context leaves no room for chunk text.",
                    code="chunk_size_exceeds_embedding_limit",
                    details={
                        "context_tokens": self.token_counter(prefix),
                        "chunk_max_tokens": limit,
                    },
                )
            pending[0:0] = [
                (piece_begin, piece_end_, piece_flags or {"oversized_sentence": True})
                for piece_begin, piece_end_ in pieces
            ]

    def _hard_split(
        self, text: str, base: int, max_tokens: int
    ) -> list[tuple[int, int]]:
        pieces: list[tuple[int, int]] = []
        current_start: int | None = None
        current_end = 0
        for word_start, word_end in _word_spans(text, base):
            # Count the joined span, whitespace included: summing word counts
            # would let the separators between them overflow the budget.
            if (
                self.token_counter(text[word_start - base : word_end - base])
                > max_tokens
            ):
                if current_start is not None:
                    pieces.append((current_start, current_end))
                    current_start = None
                pieces.extend(
                    self._split_long_word(text, base, word_start, word_end, max_tokens)
                )
                continue
            if (
                current_start is not None
                and self.token_counter(text[current_start - base : word_end - base])
                > max_tokens
            ):
                pieces.append((current_start, current_end))
                current_start = None
            if current_start is None:
                current_start = word_start
            current_end = word_end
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
