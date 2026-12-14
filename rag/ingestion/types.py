"""Internal domain types for the ingestion stages.

These are deliberately separate from the persisted backend models.  They describe
what a PDF parser hands to the structuring/chunking stages: lines with page and
positional metadata, structured blocks, section nodes and chunk spans.  The final
pipeline output is converted into the shared ``IngestionResult`` contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Line:
    """One visual text line extracted from a PDF page."""

    text: str
    page: int
    x0: float = 0.0
    x1: float = 0.0
    top: float = 0.0
    bottom: float = 0.0
    size: float = 0.0
    bold: bool = False
    column: int = 0


@dataclass(slots=True)
class PageText:
    number: int
    width: float
    height: float
    lines: list[Line] = field(default_factory=list)

    @property
    def has_text(self) -> bool:
        return any(line.text.strip() for line in self.lines)


@dataclass(slots=True)
class RawExtraction:
    pages: list[PageText]
    parser_name: str
    parser_version: str
    warnings: list[str] = field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def has_text(self) -> bool:
        return any(page.has_text for page in self.pages)


@dataclass(slots=True)
class TextBlock:
    """A normalized line-level block with document character offsets."""

    text: str
    page: int
    char_start: int
    char_end: int
    block_type: str = "body"
    section_path: str | None = None
    section_level: int | None = None
    size: float = 0.0
    bold: bool = False


@dataclass(slots=True)
class SectionNode:
    title: str
    level: int
    path: str
    kind: str
    start: int
    end: int = 0
    children: list[SectionNode] = field(default_factory=list)


@dataclass(slots=True)
class StructuredDocument:
    text: str
    blocks: list[TextBlock]
    sections: list[SectionNode]
    abstract: str | None
    references: list[str]
    page_count: int
    parser_name: str
    parser_version: str
    warnings: list[str] = field(default_factory=list)
    language: str | None = None

    def page_for_offset(self, offset: int) -> int | None:
        """Map a character offset in ``text`` to a 1-based page number."""

        page: int | None = None
        for block in self.blocks:
            if block.char_start <= offset < block.char_end:
                return block.page
            if block.char_start <= offset:
                page = block.page
        return page


@dataclass(slots=True)
class ChunkSpan:
    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    section_path: str | None
    section_level: int | None
    token_count: int
    quality_flags: dict[str, object] | None = None


@dataclass(slots=True)
class DownloadedPdf:
    path: str
    content_hash: str
    size_bytes: int
    source_url: str
    retrieved_at: str = ""
    content_type: str | None = None
