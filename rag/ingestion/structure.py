"""Document structuring: headers/footers, headings, sections, abstract, references.

The input is page-aware lines from the PDF extractor.  The output is one normalized
document text plus line-level blocks that keep page and character offsets, a
section tree, the abstract and a basic reference list.
"""

from __future__ import annotations

import re
from statistics import median

from rag.ingestion.config import IngestionConfig
from rag.ingestion.preprocess import (
    detect_language_hint,
    normalize_line,
)
from rag.ingestion.types import (
    Line,
    PageText,
    RawExtraction,
    SectionNode,
    StructuredDocument,
    TextBlock,
)

_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+(\S.*)$")
_KEYWORD_HEADING_RE = re.compile(
    r"^(abstract|references|bibliography|acknowledg(?:e)?ments?|"
    r"appendix(?:\s+[A-Z0-9]+)?|introduction|conclusions?|related work|"
    r"background|methods?|methodology|results?|discussion|experiments?|"
    r"evaluation|limitations?)$",
    re.IGNORECASE,
)
_REFERENCE_START_RE = re.compile(r"^(?:\[\d+\]|\d+[.)]\s|[A-Z][A-Za-z'\-]+,\s)")
_PAGE_NUMBER_RE = re.compile(r"^(?:page\s+)?\d+(?:\s*(?:/|of)\s*\d+)?$", re.IGNORECASE)
_CITATION_LIKE_RE = re.compile(r"^\d+\.\s+[A-Z][a-z]+,\s")
_DIGITS_RE = re.compile(r"\d+")
_FIGURE_CAPTION_RE = re.compile(r"^(?:figure|fig\.|table)\s*\d+[:.]", re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"[.!?:]$")

_TOP_REGION = 0.12
_BOTTOM_REGION = 0.88


def _header_footer_keys(pages: list[PageText]) -> tuple[set[int], list[str]]:
    """Return ids of repeated header/footer/page-number lines."""

    warnings: list[str] = []
    occurrences: dict[str, set[int]] = {}
    candidates: dict[int, str] = {}
    for page in pages:
        threshold_top = page.height * _TOP_REGION
        threshold_bottom = page.height * _BOTTOM_REGION
        for line in page.lines:
            in_region = line.top <= threshold_top or line.top >= threshold_bottom
            if not in_region:
                continue
            text = normalize_line(line.text)
            if not text:
                continue
            key = _DIGITS_RE.sub("#", text.casefold())
            occurrences.setdefault(key, set()).add(page.number)
            candidates[id(line)] = key

    repeated = {
        key
        for key, pages_seen in occurrences.items()
        if len(pages_seen) >= max(2, round(len(pages) * 0.5))
    }
    removed: set[int] = set()
    for line_id, key in candidates.items():
        if key in repeated:
            removed.add(line_id)
    if removed:
        warnings.append("removed_repeated_headers_footers")
    return removed, warnings


def _is_page_number(line_text: str) -> bool:
    return bool(_PAGE_NUMBER_RE.match(line_text.strip()))


def _is_continuation(line: Line, previous: Line | None) -> bool:
    """Whether ``line`` continues the paragraph above it."""

    text = line.text.strip()
    if text[:1].islower():
        return True
    if previous is None:
        return False
    return not _SENTENCE_END_RE.search(previous.text.strip())


def _defer_interleaved_figures(lines: list[Line]) -> list[Line]:
    """Move a figure band that interrupts a paragraph below that paragraph.

    Floats (figures with their labels and caption) often sit between two halves
    of a sentence.  A contiguous quote of that sentence can then never match
    the document text.  When the line after a caption continues a paragraph,
    the caption band - the caption plus the sparsely separated label lines
    above it - is moved after the continuation.  Every line is kept and only
    the order changes.
    """

    captions = [
        index
        for index, line in enumerate(lines)
        if _FIGURE_CAPTION_RE.match(line.text.strip())
    ]
    if not captions:
        return lines

    gaps = [
        later.top - earlier.top
        for earlier, later in zip(lines, lines[1:], strict=False)
        if later.top > earlier.top
    ]
    dense_gap = median(gaps) * 1.8 if gaps else 0.0

    ordered = list(lines)
    for index in reversed(captions):
        caption = lines[index]
        # Identity, not equality: duplicate lines must not be confused.
        position = next(
            position for position, line in enumerate(ordered) if line is caption
        )
        band_start = position
        cursor = position - 1
        while cursor >= 0:
            gap = ordered[cursor + 1].top - ordered[cursor].top
            if 0 < gap <= dense_gap:
                break
            band_start = cursor
            cursor -= 1

        # The caption itself may wrap over several lines.
        caption_end = position
        while caption_end + 1 < len(ordered):
            gap = ordered[caption_end + 1].top - ordered[caption_end].top
            if gap > dense_gap or _SENTENCE_END_RE.search(
                ordered[caption_end].text.strip()
            ):
                break
            caption_end += 1

        following = caption_end + 1
        if following >= len(ordered) or not _is_continuation(
            ordered[following], ordered[caption_end]
        ):
            continue
        end = following
        while end + 1 < len(ordered) and _is_continuation(
            ordered[end + 1], ordered[end]
        ):
            end += 1

        band = ordered[band_start : caption_end + 1]
        rest = ordered[caption_end + 1 : end + 1]
        ordered[band_start : end + 1] = rest + band
    return ordered


def _is_heading(text: str, size: float, body_size: float, bold: bool) -> bool:
    if not text or len(text) > 110:
        return False
    words = text.split()
    if len(words) > 14:
        return False
    if _CITATION_LIKE_RE.match(text):
        return False
    if _KEYWORD_HEADING_RE.match(_strip_numbering(text).strip(" :.")):
        return True
    numbered = _NUMBERED_HEADING_RE.match(text)
    if numbered and len(numbered.group(2).split()) <= 10:
        title = numbered.group(2)
        if title[:1].isupper() and not title.endswith("."):
            return True
    large = body_size > 0 and size >= body_size * 1.15
    all_caps = (
        text.isupper() and sum(char.isalpha() for char in text) >= 3 and len(words) <= 8
    )
    if not (large or bold or all_caps):
        return False
    if not text[:1].isupper() or text.endswith("."):
        return False
    # Very short fragments ("A", "X", "QK T", "BLEU") are formula, figure or
    # table labels far more often than headings; requiring a few letters and a
    # minimum length keeps them out of the section tree.
    if sum(char.isalpha() for char in text) < 4:
        return False
    if len(words) == 1 and len(text.strip()) < 6:
        return False
    return True


def _strip_numbering(text: str) -> str:
    return _NUMBERED_HEADING_RE.sub(lambda match: match.group(2), text, count=1)


def _heading_level(text: str, size: float, body_size: float) -> int:
    numbered = _NUMBERED_HEADING_RE.match(text)
    if numbered:
        return numbered.group(1).count(".") + 1
    if body_size > 0 and size >= body_size * 1.25:
        return 1
    return 2 if body_size > 0 and size >= body_size * 1.1 else 1


def _section_kind(title: str) -> str:
    cleaned = _strip_numbering(title).strip(" :.").casefold()
    if cleaned.startswith("abstract"):
        return "abstract"
    if cleaned in {"references", "bibliography"}:
        return "references"
    if cleaned.startswith("acknowledg"):
        return "acknowledgements"
    return "body"


def _append_line(
    text: str,
    blocks: list[TextBlock],
    line_text: str,
    page: int,
    *,
    size: float,
    bold: bool,
) -> tuple[str, TextBlock]:
    dehyphenated = text.endswith("-") and line_text[:1].islower()
    if dehyphenated and blocks:
        previous = blocks[-1]
        text = text[:-1]
        previous.char_end -= 1
        previous.text = previous.text[:-1]
        start = len(text)
        text += line_text
    else:
        start = len(text) + (1 if text else 0)
        text += ("\n" if text else "") + line_text
    end = len(text)
    block = TextBlock(
        text=line_text,
        page=page,
        char_start=start,
        char_end=end,
        size=size,
        bold=bold,
    )
    blocks.append(block)
    return text, block


def build_structured_document(
    extraction: RawExtraction, config: IngestionConfig | None = None
) -> StructuredDocument:
    config = config or IngestionConfig()
    warnings = list(extraction.warnings)
    removed_lines, header_warnings = _header_footer_keys(extraction.pages)
    warnings.extend(header_warnings)

    all_lines = [
        line for page in extraction.pages for line in page.lines if line.text.strip()
    ]
    sizes = [line.size for line in all_lines if line.size > 0]
    body_size = median(sizes) if sizes else 0.0

    blocks: list[TextBlock] = []
    text = ""
    for page in extraction.pages:
        page_lines = [line for line in page.lines if id(line) not in removed_lines]
        for line in _defer_interleaved_figures(page_lines):
            line_text = normalize_line(line.text)
            if not line_text:
                continue
            if _is_page_number(line_text) and line.top >= page.height * _BOTTOM_REGION:
                continue
            heading = _is_heading(line_text, line.size, body_size, line.bold)
            text, block = _append_line(
                text,
                blocks,
                line_text,
                page.number,
                size=line.size,
                bold=line.bold,
            )
            block.block_type = "heading" if heading else "body"

    text = text.strip()
    sections = _build_sections(blocks, body_size)
    abstract = _extract_abstract(blocks, sections)
    references = _extract_references(blocks, sections)
    language_hint = detect_language_hint(text)
    if language_hint:
        warnings.append("possible_non_english_document")

    return StructuredDocument(
        text=text,
        blocks=blocks,
        sections=sections,
        abstract=abstract,
        references=references,
        page_count=extraction.page_count,
        parser_name=extraction.parser_name,
        parser_version=extraction.parser_version,
        warnings=_dedupe(warnings),
        language=language_hint,
    )


def _build_sections(blocks: list[TextBlock], body_size: float) -> list[SectionNode]:
    sections: list[SectionNode] = []
    stack: list[SectionNode] = []
    current: SectionNode | None = None

    for index, block in enumerate(blocks):
        if block.block_type != "heading":
            if current is not None:
                block.section_path = current.path
                block.section_level = current.level
            continue
        level = _heading_level(block.text, block.size, body_size)
        while stack and stack[-1].level >= level:
            stack.pop().end = index
        current = stack[-1] if stack else None
        if (
            not sections
            and not _NUMBERED_HEADING_RE.match(block.text)
            and not _KEYWORD_HEADING_RE.match(block.text.strip(" :."))
            and body_size > 0
            and block.size >= body_size * 1.5
        ):
            block.block_type = "title"
            continue
        title = block.text.strip()
        path = " > ".join([node.title for node in stack] + [title])
        node = SectionNode(
            title=title,
            level=level,
            path=path,
            kind=_section_kind(block.text),
            start=index,
        )
        sections.append(node)
        if stack:
            stack[-1].children.append(node)
        stack.append(node)
        current = node
        block.section_path = path
        block.section_level = level

    for node in stack:
        node.end = len(blocks)
    for node in sections:
        node.path = node.path or node.title
    return sections


def _extract_abstract(
    blocks: list[TextBlock], sections: list[SectionNode]
) -> str | None:
    for section in sections:
        if section.kind != "abstract":
            continue
        parts = [
            block.text
            for block in blocks[section.start + 1 : section.end]
            if block.block_type == "body" and block.section_path == section.path
        ]
        return " ".join(parts).strip() or None
    for block in blocks:
        if block.block_type != "body":
            continue
        match = re.match(r"^abstract[\s.:-]+(.+)$", block.text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        break
    return None


def _extract_references(
    blocks: list[TextBlock], sections: list[SectionNode]
) -> list[str]:
    reference_ranges = [
        (section.start, section.end)
        for section in sections
        if section.kind == "references"
    ]
    if not reference_ranges:
        return []
    lines: list[str] = []
    for start, end in reference_ranges:
        for block in blocks[start + 1 : end]:
            block.block_type = "reference"
            lines.append(block.text)
    entries: list[str] = []
    current: list[str] = []
    for line in lines:
        if _REFERENCE_START_RE.match(line) and current:
            entries.append(" ".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        entries.append(" ".join(current).strip())
    return [entry for entry in entries if len(entry) >= 10]


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


__all__ = ["build_structured_document"]
