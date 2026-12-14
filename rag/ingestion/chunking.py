"""Section-aware chunking.

Chunks never cross section boundaries, the abstract is kept as its own chunk(s),
and the reference list is excluded.  Splitting happens on sentence boundaries with
a configurable token overlap; an oversized sentence is split on word boundaries.
Chunk text is always an exact slice of the normalized document text so it can be
used verbatim for quote verification.

A section's own body blocks may be interrupted by nested subsections.  Each
contiguous run of a section's own text is chunked separately, so a parent
section's chunk never contains a child section's prose.  Table rows are merged
into the preceding sentence where one exists, oversized spans containing table
rows split on line boundaries (rows are never cut mid-row), and chunks that
are still mostly table rows are flagged ``table_fragment``.  A table longer
than the chunk budget still produces header-less continuation chunks (chunk
text must remain an exact document slice, so a header cannot be repeated);
those chunks are flagged and exposed to retrieval via chunk metadata.
"""

from __future__ import annotations

import re

from rag.ingestion.config import IngestionConfig
from rag.ingestion.context import embedding_context_prefix
from rag.ingestion.contracts import IngestionError
from rag.ingestion.tokens import TokenCounter, estimate_tokens
from rag.ingestion.types import ChunkSpan, SectionNode, StructuredDocument

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")
_NUMERIC_TOKEN_RE = re.compile(r"[-−+]?\d+(?:[.,]\d+)?%?")
# A chunk is a table fragment when most of its lines are table rows.
_TABLE_FRAGMENT_RATIO = 0.6
_TABLE_ROW_NUMERIC_SHARE = 0.4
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


def _line_spans(text: str, base: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped:
            start = offset + (len(line) - len(line.lstrip()))
            spans.append((base + start, base + start + len(stripped)))
        offset += len(line)
    return spans


def _looks_like_table_row(text: str) -> bool:
    """Whether a line is a table row: several numeric cells.

    Trailing sentence punctuation on the last cell ("79.1.") does not
    disqualify a row; the numeric share requirement keeps prose out.
    """

    stripped = text.strip()
    if not stripped:
        return False
    tokens = stripped.split()
    if len(tokens) < 3:
        return False
    numeric = sum(
        1 for token in tokens if _NUMERIC_TOKEN_RE.fullmatch(token.rstrip(".,;"))
    )
    return numeric >= 2 and numeric / len(tokens) >= _TABLE_ROW_NUMERIC_SHARE


def _starts_with_table_row(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and _looks_like_table_row(stripped.splitlines()[0])


def _merge_table_spans(
    text: str, base: int, spans: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Attach table spans to the preceding span so no chunk starts with a row."""

    merged: list[tuple[int, int]] = []
    for span in spans:
        if merged and _starts_with_table_row(text[span[0] - base : span[1] - base]):
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)
    return merged


def _is_table_fragment(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    row_lines = [line for line in lines if _looks_like_table_row(line)]
    if len(row_lines) / len(lines) >= _TABLE_FRAGMENT_RATIO:
        return True
    total_chars = sum(len(line) for line in lines)
    row_chars = sum(len(line) for line in row_lines)
    return total_chars > 0 and row_chars / total_chars >= _TABLE_FRAGMENT_RATIO


def _has_table_row(text: str) -> bool:
    return any(_looks_like_table_row(line) for line in text.splitlines())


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
            prefix = embedding_context_prefix(
                self.config.embedding_input_policy, title, section.path
            )
            budget = self._content_budget(title, section.path)
            for start, end in self._section_spans(document, section):
                section_text = document.text[start:end]
                if not section_text.strip():
                    continue
                for chunk_start, chunk_end, flags in self._split(
                    section_text, start, budget
                ):
                    for final_start, final_end, final_flags in self._fit(
                        document.text, chunk_start, chunk_end, flags, prefix, budget
                    ):
                        chunk_text = document.text[final_start:final_end]
                        quality_flags = dict(final_flags or {})
                        if _is_table_fragment(chunk_text):
                            quality_flags["table_fragment"] = True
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
                                quality_flags=quality_flags or None,
                            )
                        )
        return chunks

    def _include_section(self, section: SectionNode) -> bool:
        if section.kind == "references":
            return False
        if section.kind == "acknowledgements":
            return self.config.keep_acknowledgements
        # "front_matter" sections are only materialised for substantive prose
        # orphaned before the first heading; keep that prose retrievable.
        return section.kind in {"abstract", "body", "front_matter"}

    def _content_budget(self, title: str | None, section_path: str) -> int:
        prefix = embedding_context_prefix(
            self.config.embedding_input_policy, title, section_path
        )
        reserved = self.token_counter(prefix) if prefix else 0
        return max(1, self.config.chunk_max_tokens - reserved)

    @staticmethod
    def _section_spans(
        document: StructuredDocument, section: SectionNode
    ) -> list[tuple[int, int]]:
        """Contiguous runs of the section's own body text.

        Nested subsections interrupt the parent's blocks; each run is chunked
        separately so a parent chunk never contains child-section prose.
        """

        spans: list[tuple[int, int]] = []
        run_start: int | None = None
        run_end = 0
        # Inclusive start: synthetic sections (inline abstracts, front matter)
        # begin at their first body block; the heading block of a normal
        # section is filtered by type/path below.
        for block in document.blocks[section.start : section.end]:
            if block.block_type == "body" and block.section_path == section.path:
                if run_start is None:
                    run_start = block.char_start
                run_end = block.char_end
            elif run_start is not None:
                spans.append((run_start, run_end))
                run_start = None
        if run_start is not None:
            spans.append((run_start, run_end))
        return spans

    def _split(
        self, text: str, base: int, max_tokens: int
    ) -> list[tuple[int, int, dict[str, object] | None]]:
        overlap_tokens = min(self.config.chunk_overlap_tokens, max(0, max_tokens - 1))
        sentences = _merge_table_spans(text, base, _sentence_spans(text, base))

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
        # Any table row in the span: split on line boundaries so rows stay
        # intact even when wrapped prose lines dilute the row share below
        # the fragment threshold.
        if _has_table_row(text):
            return self._line_split(text, base, max_tokens)
        return self._word_hard_split(text, base, max_tokens)

    def _line_split(
        self, text: str, base: int, max_tokens: int
    ) -> list[tuple[int, int]]:
        """Split table-like text on line boundaries, keeping rows intact.

        Table rows are meaningless when cut mid-row; grouping whole lines keeps
        each chunk readable.  A single line that alone exceeds the budget still
        falls back to word (then character) splitting.
        """

        pieces: list[tuple[int, int]] = []
        current_start: int | None = None
        current_end = 0
        for line_start, line_end in _line_spans(text, base):
            if (
                self.token_counter(text[line_start - base : line_end - base])
                > max_tokens
            ):
                if current_start is not None:
                    pieces.append((current_start, current_end))
                    current_start = None
                pieces.extend(
                    self._word_hard_split(
                        text[line_start - base : line_end - base],
                        line_start,
                        max_tokens,
                    )
                )
                continue
            if (
                current_start is not None
                and self.token_counter(text[current_start - base : line_end - base])
                > max_tokens
            ):
                pieces.append((current_start, current_end))
                current_start = None
            if current_start is None:
                current_start = line_start
            current_end = line_end
        if current_start is not None:
            pieces.append((current_start, current_end))
        return pieces

    def _word_hard_split(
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
