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
    hyphen_join_mode,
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
# The arXiv identifier stamp ("arXiv:2201.00978v1 [cs.CV] 4 Jan 2022") is
# boilerplate on the first page of every arXiv PDF; it is never evidence.
_ARXIV_STAMP_RE = re.compile(
    r"^arxiv:\s*\d{4}\.\d{4,5}(?:v\d+)?\s*(?:\[[^\]]+\])?\s*"
    r"(?:(?:\d{1,2}\s+\w+\s+\d{4}|\w+\s+\d{1,2},?\s+\d{4})\s*)?(?:\d{1,3})?$",
    re.IGNORECASE,
)
# Inline abstract body text ("Abstract—We propose …", "Abstract: …") with no
# separate heading line; such blocks appear before the first structural heading.
_INLINE_ABSTRACT_RE = re.compile(r"^abstract(?:\s*[-—–.:]\s*|\s+)\S.*$", re.IGNORECASE)
_ABBREVIATION_END_RE = re.compile(
    r"(?:\bfig|\beq|\bsec|\bal|\be\.g|\bi\.e|\bet\s+al)\.$", re.IGNORECASE
)
# A table row: a model/label followed by at least two numeric cells, e.g.
# "AS-MLP-T [18] 28 4.4 862 81.3" or "ResNet-50 25.6 4.1 1226 79.1".  Such rows
# are all-caps-ish and short, so they would otherwise pass the all-caps heading
# rule when the parser provides no font metadata (pypdf).
_TABLE_ROW_RE = re.compile(r"^(?:.*?\S\s+)?\d+(?:\.\d+)?(?:\s+\d+(?:\.\d+)?){1,}.*$")
# Numbered list items ("1) pyramid architecture, and") are prose, not headings.
# Numbered section headings ("1. Introduction") start with a capital and are
# handled by the numbered-heading rule instead.
_LIST_ITEM_RE = re.compile(r"^\d+[.)]\s+(?![A-Z])")

_TOP_REGION = 0.12
_BOTTOM_REGION = 0.88
_MIN_HEADING_ALPHA = 4
_MAX_HEADING_CHARS = 110
_MAX_HEADING_WORDS = 14
_MAX_NUMBERED_TITLE_WORDS = 10
_MAX_CAPS_HEADING_WORDS = 8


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


def _is_figure_label(line: Line) -> bool:
    """A short, sentence-less line that labels a figure (e.g. "(a) TNT").

    Only used to extend a caption band: parsers without geometry (pypdf) give
    every line the same gap, so the spacing heuristic alone cannot tell a label
    from a prose line.  Headings are never labels.
    """

    text = line.text.strip()
    if not text or len(text.split()) > 4 or _SENTENCE_END_RE.search(text):
        return False
    if _NUMBERED_HEADING_RE.match(text) or _KEYWORD_HEADING_RE.match(text.strip(" :.")):
        return False
    if text.endswith(("-", ",")):
        return False
    return any(character.isalpha() for character in text)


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
            if 0 < gap <= dense_gap and not _is_figure_label(ordered[cursor]):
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


def _is_table_row(text: str) -> bool:
    """Whether ``text`` looks like a table row rather than a heading.

    Requires at least two numeric cells after some label, which keeps genuine
    numbered headings ("2.1 Chunking", "3.2 Attention") out: their numbering is
    one leading token, not a run of trailing numbers.
    """

    if not _TABLE_ROW_RE.match(text):
        return False
    numbers = _DIGITS_RE.findall(text)
    return len(numbers) >= 2 and not _NUMBERED_HEADING_RE.match(text)


def _has_word_like_caps(text: str) -> bool:
    """All-caps text with at least one real word (not a symbol/label soup)."""

    longest = max((len(word) for word in text.split()), default=0)
    # A real heading word is alphabetic: "ACKNOWLEDGEMENTS", "APPENDIX".
    # Table headers like "EN-DE EN-FR" only contain hyphenated abbreviations.
    longest_alpha = max(
        (len(word) for word in text.split() if word.isalpha()), default=0
    )
    letters = sum(1 for character in text if character.isalpha())
    # A single chapter/section number is fine ("CHAPTER 1 INTRODUCTION");
    # several numeric groups mark table rows and citation tails
    # ("ICCV , 2021. 1, 2, 3, 4"), which are not headings.
    digit_groups = _DIGITS_RE.findall(text)
    return (
        longest >= 4
        and longest_alpha >= 4
        and letters >= _MIN_HEADING_ALPHA
        and len(digit_groups) <= 1
    )


def _is_heading(
    text: str,
    size: float,
    body_size: float,
    bold: bool,
    *,
    has_font_metadata: bool = True,
) -> bool:
    if not text or len(text) > _MAX_HEADING_CHARS:
        return False
    words = text.split()
    if len(words) > _MAX_HEADING_WORDS:
        return False
    if _CITATION_LIKE_RE.match(text) or _is_table_row(text):
        return False
    if _LIST_ITEM_RE.match(text):
        return False
    if _KEYWORD_HEADING_RE.match(_strip_numbering(text).strip(" :.")):
        return True
    numbered = _NUMBERED_HEADING_RE.match(text)
    if numbered and len(numbered.group(2).split()) <= _MAX_NUMBERED_TITLE_WORDS:
        title = numbered.group(2)
        if title[:1].isupper() and not title.endswith("."):
            return True
    large = body_size > 0 and size >= body_size * 1.15
    all_caps = (
        text.isupper()
        and sum(char.isalpha() for char in text) >= 3
        and len(words) <= _MAX_CAPS_HEADING_WORDS
    )
    # Word-like all-caps is a heading signal with or without font metadata:
    # same-size non-bold caps headings exist in real journal styles, and
    # LaTeX bold fonts are often not literally named "bold".  Table rows are
    # rejected above; caps table *headers* are rejected by lookahead in
    # ``build_structured_document`` (a header is followed by table rows).
    # ``has_font_metadata`` is retained for call-site compatibility.
    caps_signal = all_caps and _has_word_like_caps(text)
    if not (large or bold or caps_signal):
        return False
    if not text[:1].isupper() or text.endswith("."):
        return False
    # Very short fragments ("A", "X", "QK T", "BLEU") are formula, figure or
    # table labels far more often than headings; requiring a few letters and a
    # minimum length keeps them out of the section tree.
    if sum(char.isalpha() for char in text) < _MIN_HEADING_ALPHA:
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
    # Dehyphenate with the same rule as ``join_hyphenated_lines``: broken words
    # ("informa-" + "tion,") drop the hyphen, compounds ("state-of-" +
    # "the-art", "MLP-" + "Mixer") keep it, and the line break is removed in
    # both cases so the word stays one contiguous token in the document text.
    mode = hyphen_join_mode(blocks[-1].text, line_text) if blocks else "break"
    if mode == "drop":
        previous = blocks[-1]
        text = text[:-1]
        previous.char_end -= 1
        previous.text = previous.text[:-1]
        start = len(text)
        text += line_text
    elif mode == "keep":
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


def _following_line_texts(ordered: list[Line], position: int, count: int) -> list[str]:
    texts: list[str] = []
    for line in ordered[position + 1 :]:
        text = normalize_line(line.text)
        if text:
            texts.append(text)
        if len(texts) >= count:
            break
    return texts


def _apply_heading_context(ordered: list[Line], position: int, line_text: str) -> bool:
    """Context checks that per-line heading detection cannot make.

    - A caps line immediately followed by table rows is a table header, not
      a section heading ("MODEL PARAMS FLOPS THROUGHPUT" + data rows).
      Numbered/keyword headings preceding a table are real sections and are
      not suppressed.
    - A numbered line with a multi-word title immediately continued by a
      lower-case line is a numbered list item in prose, not a heading.
    """

    following = _following_line_texts(ordered, position, 3)
    numbered = _NUMBERED_HEADING_RE.match(line_text)
    if numbered:
        title_words = numbered.group(2).split()
        if (
            len(title_words) >= 4
            and following
            and following[0][:1].islower()
            and not line_text.endswith(".")
        ):
            return False
        return True
    if line_text.isupper() and not _KEYWORD_HEADING_RE.match(
        _strip_numbering(line_text).strip(" :.")
    ):
        # Table headers are followed by data rows; column-split tables (e.g.
        # Attention's BLEU table under pdfplumber) emit the label and its
        # numeric cells as separate lines, so numeric fragments also count.
        rows = sum(
            1
            for text in following
            if _is_table_row(text) or _is_numeric_cell_line(text)
        )
        if rows >= 2:
            return False
    return True


_NUMERIC_CELL_RE = re.compile(r"^[-−+]?\d+(?:[.,]\d+)?%?$")


def _is_numeric_cell_line(text: str) -> bool:
    tokens = text.split()
    if not tokens:
        return False
    numeric = sum(1 for token in tokens if _NUMERIC_CELL_RE.match(token.strip("[]")))
    return numeric / len(tokens) >= 0.8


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
    # pypdf has no font information; heading detection must not treat its
    # metadata-free lines as if size and boldness had been checked.
    has_font_metadata = bool(sizes)

    blocks: list[TextBlock] = []
    text = ""
    for page in extraction.pages:
        page_lines = [line for line in page.lines if id(line) not in removed_lines]
        ordered = _defer_interleaved_figures(page_lines)
        last_index = len(ordered) - 1
        # Parsers without real coordinates (pypdf) emit full-width lines with
        # sequential tops; only then is "first/last line of the page" a
        # meaningful place to look for a page number.  With real geometry a
        # numeric content line at a page edge (a year, an axis label) must not
        # be deleted merely for its position.
        synthetic_geometry = bool(ordered) and all(
            line.x1 - line.x0 >= page.width * 0.9 for line in ordered
        )
        for position, line in enumerate(ordered):
            line_text = normalize_line(line.text)
            if not line_text:
                continue
            if _ARXIV_STAMP_RE.match(line_text):
                continue
            if _is_page_number(line_text) and (
                line.top >= page.height * _BOTTOM_REGION
                or line.top <= page.height * _TOP_REGION
                or (synthetic_geometry and position in {0, last_index})
            ):
                continue
            heading = _is_heading(
                line_text,
                line.size,
                body_size,
                line.bold,
                has_font_metadata=has_font_metadata,
            )
            if heading:
                heading = _apply_heading_context(ordered, position, line_text)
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


def _build_sections(
    blocks: list[TextBlock], body_size: float, *, allow_front_matter: bool = True
) -> list[SectionNode]:
    sections: list[SectionNode] = []
    stack: list[SectionNode] = []
    current: SectionNode | None = None
    seen_structural = False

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
        numbered = bool(_NUMBERED_HEADING_RE.match(block.text))
        keyword = bool(_KEYWORD_HEADING_RE.match(block.text.strip(" :.")))
        if (
            not seen_structural
            and not numbered
            and not keyword
            and body_size > 0
            and block.size >= body_size * 1.5
        ):
            # A display-size line before the first structural heading is the
            # document title, even if misordered front matter (e.g. a license
            # footer extracted first) already opened a pseudo-section.
            block.block_type = "title"
            continue
        if allow_front_matter and not seen_structural and not numbered and not keyword:
            # Front matter (title-page authors, affiliations, emails) is often
            # bold or large and would otherwise open a section before the
            # abstract or first numbered heading.  Demote only heading-like
            # lines that are NOT immediately followed by body text: a heading
            # followed by prose is a real (unnumbered) section whose body must
            # stay retrievable, while consecutive title-page lines are labels.
            followed_by_body = (
                index + 1 < len(blocks) and blocks[index + 1].block_type == "body"
            )
            if not followed_by_body:
                block.block_type = "front_matter"
                continue
        seen_structural = seen_structural or numbered or keyword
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
    if not sections and any(block.block_type == "front_matter" for block in blocks):
        # A document with no numbered or keyword heading at all: the front-matter
        # rule must not swallow its only sections.  Retry without it.
        for block in blocks:
            if block.block_type == "front_matter":
                block.block_type = "heading"
        return _build_sections(blocks, body_size, allow_front_matter=False)
    _materialise_orphan_sections(blocks, sections)
    return sections


def _materialise_orphan_sections(
    blocks: list[TextBlock], sections: list[SectionNode]
) -> None:
    """Give body blocks before the first section a retrievable home.

    Title-page body lines (names, affiliations) stay unsectioned, but two
    kinds of orphaned prose must not disappear from retrieval:

    - an inline abstract ("Abstract—We propose …" as body text with no
      heading line) becomes a real abstract section;
    - substantive prose before the first heading (at any length) becomes a
      front-matter section, while author metadata lines stay unsectioned.

    Synthetic sections start at their first body block; consumers filter by
    body type and section path, so the inclusive start is safe.
    """

    orphans = [
        index
        for index, block in enumerate(blocks)
        if block.block_type == "body" and not block.section_path
    ]
    if not orphans:
        return
    first_section_start = sections[0].start if sections else len(blocks)

    abstract_at = next(
        (
            index
            for index in orphans
            if _INLINE_ABSTRACT_RE.match(blocks[index].text.strip())
        ),
        None,
    )
    if abstract_at is not None:
        for index in orphans:
            if index >= abstract_at:
                blocks[index].section_path = "Abstract"
                blocks[index].section_level = 1
        sections.insert(
            0,
            SectionNode(
                title="Abstract",
                level=1,
                path="Abstract",
                kind="abstract",
                start=abstract_at,
                end=first_section_start,
            ),
        )
        orphans = [index for index in orphans if index < abstract_at]
        first_section_start = abstract_at

    # Only prose-like orphans become Front Matter.  Author metadata (names,
    # affiliations, emails, title fragments) stays unsectioned even when it
    # precedes substantive prose, and prose is preserved at any length: a
    # short sentence or a lower-case wrapped continuation is still content.
    prose_orphans = [
        index for index in orphans if not _is_metadata_line(blocks[index].text)
    ]
    if prose_orphans:
        for index in prose_orphans:
            blocks[index].section_path = "Front Matter"
            blocks[index].section_level = 1
        sections.insert(
            0,
            SectionNode(
                title="Front Matter",
                level=1,
                path="Front Matter",
                kind="front_matter",
                start=prose_orphans[0],
                end=first_section_start,
            ),
        )


_EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*")


def _is_metadata_line(text: str) -> bool:
    """Whether an orphan line is author/title metadata rather than prose.

    Metadata lines are emails, or capitalised name/affiliation/title phrases
    with almost no lower-case function words and no sentence ending.  Prose
    lines — however short — end a sentence with several words, start with a
    lower-case continuation, or contain several lower-case words.
    """

    stripped = text.strip()
    if not stripped or _EMAIL_RE.search(stripped):
        return True
    tokens = _WORD_TOKEN_RE.findall(stripped)
    if len(tokens) < 2:
        return True
    lowercase_words = [t for t in tokens if t.islower() and len(t) > 1]
    sentence_end = bool(re.search(r"[.!?]$", stripped))
    if sentence_end and len(tokens) >= 4:
        return False
    if stripped[:1].islower() and (len(tokens) >= 4 or len(lowercase_words) >= 3):
        # A wrapped prose continuation, not a title fragment such as
        # "with Pyramid Architecture".
        return False
    return len(lowercase_words) < 3


def _join_blocks(blocks: list[TextBlock]) -> str:
    """Join block texts, merging dehyphenated continuations.

    A block that starts exactly where the previous one ended continues the same
    word (``_append_line`` removed the line-break hyphen), so no space is added.
    """

    parts: list[str] = []
    previous_end: int | None = None
    for block in blocks:
        if parts and previous_end is not None and block.char_start == previous_end:
            parts[-1] += block.text
        else:
            parts.append(block.text)
        previous_end = block.char_end
    return " ".join(parts).strip()


def _extract_abstract(
    blocks: list[TextBlock], sections: list[SectionNode]
) -> str | None:
    for section in sections:
        if section.kind != "abstract":
            continue
        parts: list[TextBlock] = []
        in_caption = False
        # Inclusive start: synthetic sections (inline abstracts) begin at
        # their first body block; heading blocks are filtered out below.
        for block in blocks[section.start : section.end]:
            if block.block_type != "body" or block.section_path != section.path:
                continue
            stripped = block.text.strip()
            ends_sentence = bool(_SENTENCE_END_RE.search(stripped)) and not (
                _ABBREVIATION_END_RE.search(stripped)
            )
            if _FIGURE_CAPTION_RE.match(stripped):
                in_caption = not ends_sentence
                continue
            if in_caption:
                # Wrapped caption lines end the caption once a line closes a
                # sentence (abbreviations like "Fig." do not close it).
                in_caption = not ends_sentence
                continue
            parts.append(block)
        joined = _join_blocks(parts)
        # An inline abstract's first block carries its "Abstract—" prefix.
        joined = re.sub(
            r"^abstract(?:\s*[-—–.:]\s*|\s+)", "", joined, flags=re.IGNORECASE
        )
        return joined or None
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
