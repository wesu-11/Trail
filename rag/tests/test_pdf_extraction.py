from __future__ import annotations

import pytest

from rag.ingestion.contracts import IngestionError
from rag.ingestion.pdf import PdfExtractor
from rag.ingestion.types import Line, PageText, RawExtraction
from rag.tests.pdf_factory import build_pdf, simple_text_pdf


def _write(tmp_path, data: bytes) -> str:
    path = tmp_path / "fixture.pdf"
    path.write_bytes(data)
    return str(path)


def test_extracts_pages_and_preserves_page_numbers(tmp_path) -> None:
    path = _write(
        tmp_path,
        simple_text_pdf(
            ["First page line one.", "First page line two."], ["Second page."]
        ),
    )
    extraction = PdfExtractor().extract(path)
    assert extraction.page_count == 2
    assert [page.number for page in extraction.pages] == [1, 2]
    assert "First page line one." in extraction.pages[0].lines[0].text
    assert extraction.pages[1].lines[0].page == 2


def test_empty_page_is_preserved(tmp_path) -> None:
    path = _write(
        tmp_path,
        build_pdf([[(72, 720, "Page one text.")], [], [(72, 720, "Page three text.")]]),
    )
    extraction = PdfExtractor().extract(path)
    assert extraction.page_count == 3
    assert not extraction.pages[1].has_text
    assert extraction.pages[2].lines[0].page == 3


def test_two_column_layout_is_read_left_before_right(tmp_path) -> None:
    right = [
        (320, 720 - index * 16, f"Right column line {index}.") for index in range(5)
    ]
    left = [(72, 720 - index * 16, f"Left column line {index}.") for index in range(5)]
    page = right + left  # content stream order is deliberately right first
    path = _write(tmp_path, build_pdf([page]))
    extraction = PdfExtractor().extract(path)
    texts = [line.text for line in extraction.pages[0].lines]
    left_positions = [index for index, text in enumerate(texts) if "Left" in text]
    right_positions = [index for index, text in enumerate(texts) if "Right" in text]
    assert max(left_positions) < min(right_positions)
    assert any("two_column_layout" in warning for warning in extraction.warnings)


def test_hyphenated_line_breaks_are_dehyphenated_in_document_text(tmp_path) -> None:
    from rag.ingestion.structure import build_structured_document

    path = _write(
        tmp_path,
        simple_text_pdf(["This is a hyphen-", "ated word and more text."]),
    )
    extraction = PdfExtractor().extract(path)
    document = build_structured_document(extraction)
    assert "hyphenated" in document.text


def test_malformed_pdf_raises_invalid_pdf(tmp_path) -> None:
    path = _write(tmp_path, b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(IngestionError) as excinfo:
        PdfExtractor().extract(path)
    assert excinfo.value.code == "invalid_pdf"


def test_pdf_without_text_raises_no_extractable_text(tmp_path) -> None:
    path = _write(tmp_path, build_pdf([[], []]))
    with pytest.raises(IngestionError) as excinfo:
        PdfExtractor().extract(path)
    assert excinfo.value.code == "no_extractable_text"


def test_falls_back_to_secondary_parser() -> None:
    def broken_primary(path: str, max_pages: int | None) -> RawExtraction:
        raise RuntimeError("primary parser exploded")

    def working_fallback(path: str, max_pages: int | None) -> RawExtraction:
        return RawExtraction(
            pages=[
                PageText(
                    number=1,
                    width=612,
                    height=792,
                    lines=[Line(text="fallback text", page=1)],
                )
            ],
            parser_name="fallback",
            parser_version="1.0",
            warnings=["used_pypdf_fallback"],
        )

    extraction = PdfExtractor(
        primary=broken_primary, fallback=working_fallback
    ).extract("ignored.pdf")
    assert extraction.parser_name == "fallback"
    assert extraction.pages[0].lines[0].text == "fallback text"


def test_encrypted_error_is_classified() -> None:
    def encrypted(path: str, max_pages: int | None) -> RawExtraction:
        raise ValueError("File has not been decrypted: password required")

    with pytest.raises(IngestionError) as excinfo:
        PdfExtractor(primary=encrypted, fallback=encrypted).extract("ignored.pdf")
    assert excinfo.value.code == "encrypted_pdf"


@pytest.mark.parametrize("gap", [1.8, 2.5])
def test_tight_inter_word_gaps_are_not_concatenated(tmp_path, gap):
    """Words separated by tight gaps must stay separate words.

    Attention Is All You Need emits inter-word gaps of ~1.9-2.5pt; pdfplumber's
    3pt default merged them into "Inthisworkwepropose".  The first word is
    rendered alone to calibrate its exact width, then the next word is placed
    ``gap`` points after it.
    """
    probe_path = _write(tmp_path, build_pdf([[(100, 700, "In")]]))
    probe = PdfExtractor().extract(probe_path)
    first_x1 = probe.pages[0].lines[0].x1
    assert first_x1 > 100

    path = _write(
        tmp_path,
        build_pdf(
            [
                [
                    (100, 700, "In"),
                    (first_x1 + gap, 700, "this"),
                    (first_x1 + gap + 20.0, 700, "work"),
                ]
            ]
        ),
    )
    extraction = PdfExtractor().extract(path)
    line = extraction.pages[0].lines[0]
    assert line.text.startswith("In this")
