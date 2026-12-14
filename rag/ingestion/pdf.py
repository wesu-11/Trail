"""PDF text extraction.

pdfplumber is the primary parser (permissive license, good positional data) and
pypdf is the secondary parser.  Which one is used is decided per document from
measurable extraction quality: pdfplumber interleaves columns and emits stray
margin characters on some papers (e.g. PyramidTNT, arXiv:2201.00978), while
pypdf follows the content-stream reading order and usually produces cleaner
prose.  The comparison only runs when the primary extraction looks degraded, so
clean documents keep pdfplumber's bounding boxes (needed for column ordering and
header/footer detection) without paying for a second parse.

The extractor returns page-aware lines with bounding boxes so later stages can
preserve page references, detect repeated headers/footers and flag two-column
layouts.

Known limitations (documented in ``docs/ingestion.md``): scanned PDFs without a
text layer are unsupported, math is extracted as plain text, two-column ordering
is heuristic, and pypdf lines carry reading order but no real coordinates.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from rag.ingestion.contracts import IngestionError
from rag.ingestion.types import Line, PageText, RawExtraction

Parser = Callable[[str, int | None], RawExtraction]

_COLUMN_GAP_RATIO = 0.03
_MIN_COLUMN_LINES = 4
_LINE_TOP_TOLERANCE = 2.5
_WORD_GAP = 20.0

# -- extraction quality ------------------------------------------------------
#
# The score is a weighted sum of defect ratios (lower is better).  The weights
# encode how much each defect hurts downstream: a broken hyphen continuation
# corrupts prose and quotes, interleaved columns scramble reading order, stray
# margin characters pollute chunks, and a failed page loses evidence entirely.

_SENTENCE_END_RE = re.compile(r"[.!?:;]$")
_ALPHA_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_EDGE_PUNCTUATION_RE = re.compile(r"^[^\w]+|[^\w]+$")

# Only a degraded primary extraction is compared against the fallback.
_ADAPTIVE_QUALITY_THRESHOLD = 0.10
# The fallback must be this much better (relative) before it wins; a tie keeps
# pdfplumber, whose bounding boxes enable column ordering and header removal.
_ADAPTIVE_MIN_IMPROVEMENT = 0.25
# The secondary must retain at least this share of the primary's words; a
# parser that silently drops content cannot win on defect ratios alone.
_ADAPTIVE_MIN_COVERAGE = 0.90
# Ratios with tiny denominators (1 bad hyphen out of 1 pair) are shrunk
# toward zero with this prior count so small samples cannot dominate.
_RATIO_PRIOR = 8.0
_MAX_FRAGMENT_WORDS = 3
_MAX_FRAGMENT_CHARS = 24
_MAX_SHORT_LINE_CHARS = 6
_MARGIN_RATIO = 0.10
_COLUMN_JUMP_RATIO = 0.25
_GLUED_WORD_CHARS = 18
_EXTRACTION_FAILED_SUFFIX = "_extraction_failed"

# Signals measurable for BOTH parsers.  ``column_jump_ratio`` and
# ``short_margin_ratio`` need real coordinates, which pypdf lacks entirely;
# they still trigger a comparison for pdfplumber but must not decide it,
# otherwise missing data would always beat measured defects.
_SHARED_SIGNALS = frozenset(
    {
        "failed_page_ratio",
        "bad_hyphen_ratio",
        "broken_continuity_ratio",
        "glued_word_ratio",
    }
)


@dataclass(slots=True)
class ExtractionQuality:
    """Measured extraction quality with the individual defect signals."""

    score: float = 0.0
    signals: dict[str, float] = field(default_factory=dict)
    word_count: int = 0
    # Total extracted characters: the coverage measure.  Word counts are not
    # comparable across parsers (pdfplumber tokenises symbols separately,
    # pypdf joins them), character counts are.
    char_count: int = 0

    @property
    def needs_comparison(self) -> bool:
        return self.score >= _ADAPTIVE_QUALITY_THRESHOLD

    @property
    def shared_score(self) -> float:
        """Score over signals measurable for both parsers (see _SHARED_SIGNALS)."""

        if not self.signals:
            return self.score
        return sum(
            _SIGNAL_WEIGHTS[name] * value
            for name, value in self.signals.items()
            if name in _SHARED_SIGNALS
        )


def _clean_token(word: str) -> str:
    return _EDGE_PUNCTUATION_RE.sub("", word)


def _is_fragment(text: str) -> bool:
    """A very short line that is unlikely to be prose of its own."""

    stripped = text.strip()
    if not stripped or stripped.isdigit():
        return False
    return (
        len(stripped.split()) <= _MAX_FRAGMENT_WORDS
        and len(stripped) <= _MAX_FRAGMENT_CHARS
        and any(character.isalpha() for character in stripped)
    )


def _is_legit_hyphen_compound(first_text: str, second_text: str) -> bool:
    """Whether a hyphen break before a non-lowercase line is legitimately a compound.

    "MLP-" + "Mixer", "PyramidTNT-" + "S" and "Hire-MLP-" + "S" are model-name
    compounds; a following "(a) …" figure label merely interrupts the word.
    Neither indicates scrambled extraction.  A plain fragment followed by a
    capitalised word ("infor-" + "MATION", or another column's sentence) does.
    """

    if second_text[:1] == "(":
        return True
    fragment = first_text.split()[-1][:-1] if first_text.split() else ""
    if not fragment:
        return False
    # Any capitalised fragment (acronym "MLP", camel-case model "PyramidTNT",
    # or proper noun "New") marks a legitimate compound — the same rule
    # ``hyphen_join_mode`` applies in preprocessing.  A lower-case fragment
    # before an all-caps continuation ("infor-" + "MATION") or another
    # column's capitalised sentence is a broken/scrabbled break.
    return fragment[:1].isupper()


def _page_has_geometry(page: PageText) -> bool:
    """Whether the parser produced real horizontal coordinates for this page.

    pypdf emits full-width lines (``x0=0``, ``x1=page width``) because it has no
    layout information; coordinate-based signals must be neutral there instead of
    rewarding the missing data.
    """

    return any(
        line.x1 - line.x0 < page.width * (1 - _MARGIN_RATIO) for line in page.lines
    )


def _extraction_signals(
    extraction: RawExtraction,
) -> tuple[dict[str, float], int]:
    line_count = 0
    hyphen_pairs = 0
    bad_hyphen = 0
    broken = 0
    continuations = 0
    column_jumps = 0
    short_margin = 0
    words = 0
    glued = 0

    for page in extraction.pages:
        texts = [line.text.strip() for line in page.lines if line.text.strip()]
        line_count += len(texts)
        geometry = _page_has_geometry(page)
        for line in page.lines:
            for word in line.text.split():
                words += 1
                cleaned = _clean_token(word)
                if len(cleaned) >= _GLUED_WORD_CHARS and _ALPHA_TOKEN_RE.fullmatch(
                    cleaned
                ):
                    glued += 1
            text = line.text.strip()
            if (
                geometry
                and len(text) <= _MAX_SHORT_LINE_CHARS
                and (
                    line.x1 <= page.width * _MARGIN_RATIO
                    or line.x0 >= page.width * (1 - _MARGIN_RATIO)
                )
            ):
                short_margin += 1
        for first, second in zip(page.lines, page.lines[1:], strict=False):
            first_text = first.text.strip()
            second_text = second.text.strip()
            if not first_text or not second_text:
                continue
            if first_text.endswith("-"):
                hyphen_pairs += 1
                if not second_text[:1].islower() and not _is_legit_hyphen_compound(
                    first_text, second_text
                ):
                    bad_hyphen += 1
            if _SENTENCE_END_RE.search(first_text):
                continue
            if second_text[:1].islower():
                continuations += 1
                if geometry and abs(second.x0 - first.x0) > (
                    page.width * _COLUMN_JUMP_RATIO
                ):
                    column_jumps += 1
        for previous, middle, following in zip(
            page.lines, page.lines[1:], page.lines[2:], strict=False
        ):
            previous_text = previous.text.strip()
            if not previous_text or _SENTENCE_END_RE.search(previous_text):
                continue
            if previous_text.endswith("-"):
                continue
            if _is_fragment(middle.text) and following.text.strip()[:1].islower():
                broken += 1

    pages = max(len(extraction.pages), 1)
    failed = sum(
        1
        for warning in extraction.warnings
        if warning.endswith(_EXTRACTION_FAILED_SUFFIX)
    )
    lines = max(line_count, 1)
    signals = {
        "failed_page_ratio": failed / pages,
        "bad_hyphen_ratio": bad_hyphen / (hyphen_pairs + _RATIO_PRIOR),
        "broken_continuity_ratio": broken / lines,
        "column_jump_ratio": column_jumps / (continuations + _RATIO_PRIOR),
        "short_margin_ratio": short_margin / lines,
        "glued_word_ratio": glued / max(words, 1),
    }
    return signals, words


_SIGNAL_WEIGHTS = {
    "failed_page_ratio": 5.0,
    "bad_hyphen_ratio": 3.0,
    "broken_continuity_ratio": 2.0,
    "column_jump_ratio": 2.0,
    "short_margin_ratio": 1.0,
    "glued_word_ratio": 2.0,
}


def extraction_quality(extraction: RawExtraction) -> ExtractionQuality:
    """Score an extraction: lower is better, 0 is clean."""

    signals, word_count = _extraction_signals(extraction)
    score = sum(_SIGNAL_WEIGHTS[name] * value for name, value in signals.items())
    char_count = sum(len(line.text) for page in extraction.pages for line in page.lines)
    return ExtractionQuality(
        score=score, signals=signals, word_count=word_count, char_count=char_count
    )


def _coverage_ratio(primary: ExtractionQuality, secondary: ExtractionQuality) -> float:
    if primary.char_count <= 0:
        return 1.0
    return secondary.char_count / primary.char_count


def _prefer_secondary(primary: ExtractionQuality, secondary: ExtractionQuality) -> bool:
    """Whether the secondary parser clearly wins the comparison.

    Two ways to win, both subject to a content-coverage gate (on documents
    large enough for the ratio to mean anything):

    - shared signals (measurable for both parsers) improve by at least
      ``_ADAPTIVE_MIN_IMPROVEMENT``; or
    - the primary's reading order is severely interleaved
      (``column_jump_ratio`` >= 0.35, a geometry signal pypdf cannot produce)
      while its shared signals are no worse than the primary's.

    Stray-margin geometry defects alone never decide the comparison: the
    secondary cannot exhibit them even when its text is identical.
    """

    if primary.char_count >= 1000 and (
        _coverage_ratio(primary, secondary) < _ADAPTIVE_MIN_COVERAGE
    ):
        return False
    primary_shared = primary.shared_score
    secondary_shared = secondary.shared_score
    if primary_shared > 0 and (
        secondary_shared <= primary_shared * (1 - _ADAPTIVE_MIN_IMPROVEMENT)
    ):
        return True
    column_jump = primary.signals.get("column_jump_ratio", 0.0)
    return column_jump >= 0.35 and secondary_shared <= primary_shared


def _parser_comparison_warning(
    primary: RawExtraction,
    secondary: RawExtraction,
    primary_quality: ExtractionQuality,
    secondary_quality: ExtractionQuality,
    *,
    secondary_won: bool,
) -> str:
    coverage = _coverage_ratio(primary_quality, secondary_quality)
    return (
        "adaptive_parser_comparison:"
        f"primary={primary.parser_name}@{primary_quality.score:.3f}"
        f"|secondary={secondary.parser_name}@{secondary_quality.score:.3f}"
        f"|shared_primary={primary_quality.shared_score:.3f}"
        f"|shared_secondary={secondary_quality.shared_score:.3f}"
        f"|coverage={coverage:.2f}"
        f"|decision={'secondary' if secondary_won else 'primary'}"
    )


# pdfplumber breaks "words" on horizontal character gaps.  Its 3pt default
# merges words in tightly kerned PDFs (e.g. Attention Is All You Need emits
# inter-word gaps of ~1.9-2.5pt), producing text like "Inthisworkwepropose".
# 1.5pt keeps real intra-word kerning (0-1pt in that paper) together while
# recovering the spaces.
_X_TOLERANCE = 1.5


def _group_words(words: list[dict], page_number: int) -> list[Line]:
    ordered = sorted(words, key=lambda word: (round(float(word["top"]), 1), word["x0"]))
    groups: list[list[dict]] = []
    for word in ordered:
        if groups and abs(float(word["top"]) - float(groups[-1][0]["top"])) <= (
            _LINE_TOP_TOLERANCE
        ):
            groups[-1].append(word)
        else:
            groups.append([word])

    lines: list[Line] = []
    for group in groups:
        group.sort(key=lambda word: word["x0"])
        runs: list[list[dict]] = []
        for word in group:
            if runs and float(word["x0"]) - float(runs[-1][-1]["x1"]) <= _WORD_GAP:
                runs[-1].append(word)
            else:
                runs.append([word])
        for run in runs:
            text = " ".join(str(word["text"]) for word in run).strip()
            if not text:
                continue
            sizes = [float(word.get("size") or 0.0) for word in run]
            fontnames = [str(word.get("fontname") or "") for word in run]
            lines.append(
                Line(
                    text=text,
                    page=page_number,
                    x0=min(float(word["x0"]) for word in run),
                    x1=max(float(word["x1"]) for word in run),
                    top=min(float(word["top"]) for word in run),
                    bottom=max(float(word["bottom"]) for word in run),
                    size=max(sizes) if sizes else 0.0,
                    bold=any("bold" in name.lower() for name in fontnames),
                )
            )
    return lines


def order_page_lines(lines: list[Line], page_width: float) -> tuple[list[Line], bool]:
    """Order lines in reading order, correcting a simple two-column layout.

    Returns the ordered lines and whether a two-column layout was detected.  Full
    width lines (titles, wide equations) act as band separators; inside a band the
    left column is read before the right column.
    """

    if len(lines) < _MIN_COLUMN_LINES:
        return sorted(lines, key=lambda line: line.top), False

    middle = page_width / 2
    gap = page_width * _COLUMN_GAP_RATIO
    left = [line for line in lines if line.x1 <= middle + gap]
    right = [line for line in lines if line.x0 >= middle - gap]
    spanning = [
        line
        for line in lines
        if not (line.x1 <= middle + gap or line.x0 >= middle - gap)
    ]

    two_column = (
        len(left) >= _MIN_COLUMN_LINES
        and len(right) >= _MIN_COLUMN_LINES
        and len(spanning) < len(lines) / 2
        and (min(line.x0 for line in right) - max(line.x1 for line in left)) > gap
    )
    if not two_column:
        return sorted(lines, key=lambda line: line.top), False

    ordered: list[Line] = []
    band: list[Line] = []
    for line in sorted(lines, key=lambda line: line.top):
        if line in spanning:
            ordered.extend(_order_band(band, middle))
            band = []
            ordered.append(line)
        else:
            band.append(line)
    ordered.extend(_order_band(band, middle))
    return ordered, True


def _order_band(band: list[Line], middle: float) -> list[Line]:
    left = sorted(
        (line for line in band if line.x1 <= middle), key=lambda line: line.top
    )
    right = sorted(
        (line for line in band if line.x1 > middle), key=lambda line: line.top
    )
    return left + right


def _extract_with_pdfplumber(path: str, max_pages: int | None) -> RawExtraction:
    import pdfplumber

    pages: list[PageText] = []
    warnings: list[str] = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            if max_pages is not None and number > max_pages:
                warnings.append("max_pages_reached")
                break
            try:
                words = page.extract_words(
                    x_tolerance=_X_TOLERANCE,
                    use_text_flow=False,
                    keep_blank_chars=False,
                    extra_attrs=["size", "fontname"],
                )
            except Exception:  # noqa: BLE001 - a broken page must not kill the paper
                words = []
                warnings.append(f"page_{number}_extraction_failed")
            lines = _group_words(words or [], number)
            ordered, two_column = order_page_lines(lines, float(page.width))
            if two_column:
                warnings.append(f"page_{number}_two_column_layout")
            pages.append(
                PageText(
                    number=number,
                    width=float(page.width),
                    height=float(page.height),
                    lines=ordered,
                )
            )
    return RawExtraction(
        pages=pages,
        parser_name="pdfplumber",
        # The tolerance is part of the extraction behavior: documents parsed
        # with different settings must not be reused from the database.
        parser_version=(
            f"{getattr(pdfplumber, '__version__', 'unknown')}+xt{_X_TOLERANCE:g}"
        ),
        warnings=warnings,
    )


def _extract_with_pypdf(path: str, max_pages: int | None) -> RawExtraction:
    import pypdf

    reader = pypdf.PdfReader(path)
    if reader.is_encrypted:
        raise IngestionError(
            "The PDF is encrypted.", code="encrypted_pdf", retryable=False
        )
    pages: list[PageText] = []
    warnings: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        if max_pages is not None and number > max_pages:
            warnings.append("max_pages_reached")
            break
        try:
            text = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            text = ""
            warnings.append(f"page_{number}_extraction_failed")
        box = page.mediabox
        width = float(box.width) if box is not None else 612.0
        height = float(box.height) if box is not None else 792.0
        lines = [
            Line(text=raw.strip(), page=number, x0=0.0, x1=width, top=index * 12.0)
            for index, raw in enumerate(text.splitlines())
            if raw.strip()
        ]
        pages.append(PageText(number=number, width=width, height=height, lines=lines))
    return RawExtraction(
        pages=pages,
        parser_name="pypdf",
        parser_version=getattr(pypdf, "__version__", "unknown"),
        warnings=warnings + ["used_pypdf_parser"],
    )


def _looks_encrypted(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return (
        "password" in name
        or "decrypt" in name
        or "encrypted" in message
        or "password" in message
        or "decrypt" in message
    )


class PdfExtractor:
    """Extract text with pdfplumber, choosing pypdf when it extracts better.

    The secondary parser runs when the primary produced no text, failed, or
    scored poorly on the extraction-quality signals (see ``extraction_quality``).
    It replaces the primary only if it is clearly better; otherwise the primary
    result is kept.
    """

    def __init__(
        self,
        primary: Parser | None = None,
        fallback: Parser | None = None,
        *,
        adaptive: bool = True,
    ) -> None:
        self._primary = primary or _extract_with_pdfplumber
        self._fallback = fallback or _extract_with_pypdf
        self._adaptive = adaptive

    def extract(self, path: str, *, max_pages: int | None = None) -> RawExtraction:
        warnings: list[str] = []
        primary_error: BaseException | None = None
        primary: RawExtraction | None = None
        try:
            primary = self._primary(path, max_pages)
        except IngestionError:
            raise
        except BaseException as exc:  # noqa: BLE001 - classify parser failures
            if _looks_encrypted(exc):
                raise IngestionError(
                    "The PDF is encrypted.",
                    code="encrypted_pdf",
                    details={"cause": type(exc).__name__},
                ) from exc
            primary_error = exc

        primary_quality = (
            extraction_quality(primary)
            if primary is not None and primary.has_text
            else None
        )
        needs_secondary = (
            primary is None
            or not primary.has_text
            or (
                self._adaptive
                and primary_quality is not None
                and primary_quality.needs_comparison
            )
        )
        if not needs_secondary:
            assert primary is not None
            return primary
        if primary is not None:
            warnings.extend(primary.warnings)
        if primary_error is not None:
            warnings.append(f"primary_parser_failed:{type(primary_error).__name__}")

        def keep_primary(*extras: str) -> RawExtraction:
            assert primary is not None
            primary.warnings = warnings + list(extras)
            return primary

        try:
            secondary = self._fallback(path, max_pages)
        except IngestionError as exc:
            # A usable primary text is never thrown away because the secondary
            # parser objects (e.g. an encryption check on an already-read file).
            if primary is not None and primary.has_text:
                primary.warnings = warnings + [f"secondary_parser_failed:{exc.code}"]
                return primary
            raise
        except BaseException as exc:  # noqa: BLE001
            if primary is not None and primary.has_text:
                # The primary text is usable; a secondary crash (including an
                # encryption complaint about an already-read file) must not
                # lose it.  Mirrors the IngestionError branch above.
                return keep_primary(f"secondary_parser_failed:{type(exc).__name__}")
            if _looks_encrypted(exc):
                raise IngestionError(
                    "The PDF is encrypted.",
                    code="encrypted_pdf",
                    details={"cause": type(exc).__name__},
                ) from exc
            raise IngestionError(
                "The PDF could not be read.",
                code="invalid_pdf",
                details={
                    "primary_error": type(primary_error).__name__
                    if primary_error
                    else None,
                    "fallback_error": type(exc).__name__,
                },
            ) from exc

        if not secondary.has_text:
            if primary is not None and primary.has_text:
                primary.warnings = warnings + secondary.warnings
                return primary
            raise IngestionError(
                "No extractable text found in PDF (it may be scanned).",
                code="no_extractable_text",
                details={"warnings": warnings + secondary.warnings},
            )

        if primary is not None and primary.has_text and primary_quality is not None:
            secondary_quality = extraction_quality(secondary)
            comparison = _parser_comparison_warning(
                primary,
                secondary,
                primary_quality,
                secondary_quality,
                secondary_won=True,
            )
            if not _prefer_secondary(primary_quality, secondary_quality):
                kept = _parser_comparison_warning(
                    primary,
                    secondary,
                    primary_quality,
                    secondary_quality,
                    secondary_won=False,
                )
                return keep_primary(
                    "kept_primary_parser"
                    + (f":{primary.parser_name}" if primary.parser_name else ""),
                    kept,
                )
            secondary.warnings = (
                warnings
                + secondary.warnings
                + [
                    f"adaptive_parser_selection:{primary.parser_name}"
                    f"->{secondary.parser_name}",
                    comparison,
                ]
            )
            return secondary

        secondary.warnings = warnings + secondary.warnings
        return secondary


__all__ = [
    "ExtractionQuality",
    "PdfExtractor",
    "Parser",
    "extraction_quality",
    "order_page_lines",
]
