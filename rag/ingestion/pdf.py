"""PDF text extraction.

pdfplumber is the primary parser (permissive license, good text extraction) and
pypdf is the fallback for simple documents.  The extractor returns page-aware
lines with bounding boxes so later stages can preserve page references, detect
repeated headers/footers and flag two-column layouts.

Known limitations (documented in ``docs/ingestion.md``): scanned PDFs without a
text layer are unsupported, math is extracted as plain text, and two-column
ordering is heuristic.
"""

from __future__ import annotations

from collections.abc import Callable

from rag.ingestion.contracts import IngestionError
from rag.ingestion.types import Line, PageText, RawExtraction

Parser = Callable[[str, int | None], RawExtraction]

_COLUMN_GAP_RATIO = 0.03
_MIN_COLUMN_LINES = 4
_LINE_TOP_TOLERANCE = 2.5
_WORD_GAP = 20.0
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
        warnings=warnings + ["used_pypdf_fallback"],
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
    """Extract text with pdfplumber, falling back to pypdf on failure."""

    def __init__(
        self,
        primary: Parser | None = None,
        fallback: Parser | None = None,
    ) -> None:
        self._primary = primary or _extract_with_pdfplumber
        self._fallback = fallback or _extract_with_pypdf

    def extract(self, path: str, *, max_pages: int | None = None) -> RawExtraction:
        warnings: list[str] = []
        primary_error: BaseException | None = None
        try:
            extraction = self._primary(path, max_pages)
            if extraction.has_text:
                return extraction
            warnings.extend(extraction.warnings)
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

        try:
            extraction = self._fallback(path, max_pages)
        except IngestionError:
            raise
        except BaseException as exc:  # noqa: BLE001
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

        if not extraction.has_text:
            raise IngestionError(
                "No extractable text found in PDF (it may be scanned).",
                code="no_extractable_text",
                details={"warnings": warnings + extraction.warnings},
            )
        extraction.warnings = warnings + extraction.warnings
        return extraction


__all__ = [
    "PdfExtractor",
    "Parser",
    "order_page_lines",
]
