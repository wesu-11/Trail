from __future__ import annotations

import pytest

from rag.ingestion.contracts import IngestionError
from rag.ingestion.pdf import (
    PdfExtractor,
    _prefer_secondary,
    extraction_quality,
)
from rag.ingestion.types import Line, PageText, RawExtraction
from rag.tests.pdf_factory import build_pdf, sample_paper_pdf, simple_text_pdf


def _write(tmp_path, data: bytes) -> str:
    path = tmp_path / "fixture.pdf"
    path.write_bytes(data)
    return str(path)


def _extraction(
    *page_lines: list[str], warnings: list[str] | None = None
) -> RawExtraction:
    return RawExtraction(
        pages=[
            PageText(
                number=index,
                width=612.0,
                height=792.0,
                lines=[
                    Line(text=text, page=index, top=float(position * 14))
                    for position, text in enumerate(lines)
                ],
            )
            for index, lines in enumerate(page_lines, start=1)
        ],
        parser_name="stub",
        parser_version="1",
        warnings=list(warnings or []),
    )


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


# -- adaptive parser selection ---------------------------------------------
#
# PyramidTNT (arXiv:2201.00978) is the motivating failure: pdfplumber
# interleaves the two columns (wide table rows defeat its gutter detector) and
# emits stray margin characters, while pypdf follows the content-stream reading
# order.  The synthetic fixture reproduces the layout without the paper file.


def _two_column_with_wide_rows_pdf(width: int = 612) -> bytes:
    left = [
        (72, 700 - index * 16, f"Left column line {index} continues the paragraph")
        for index in range(12)
    ]
    right = [
        (322, 700 - index * 16, f"right column line {index} continues the paragraph")
        for index in range(12)
    ]
    # Wide rows span the gutter, so a vertical gutter cannot be assumed (this is
    # why pdfplumber's column detector fails on table-heavy pages).
    rows = [
        (
            72,
            480 - index * 14,
            f"Spanning table row {index} with many cells "
            "1 2 3 4 5 6 7 8 9 10 11 12 13 14",
        )
        for index in range(24)
    ]
    # Content-stream order is the correct reading order: left, right, rows.
    return build_pdf([left + right + rows], width=width)


def test_clean_pdf_keeps_the_primary_parser(tmp_path) -> None:
    path = _write(tmp_path, sample_paper_pdf())
    extraction = PdfExtractor().extract(path)
    assert extraction.parser_name == "pdfplumber"
    assert not any("adaptive_parser_selection" in w for w in extraction.warnings)


def test_interleaved_two_column_pdf_switches_to_pypdf(tmp_path) -> None:
    path = _write(tmp_path, _two_column_with_wide_rows_pdf())
    extraction = PdfExtractor().extract(path)
    assert extraction.parser_name == "pypdf"
    assert any("adaptive_parser_selection" in w for w in extraction.warnings)
    texts = [line.text for line in extraction.pages[0].lines]
    left_positions = [i for i, t in enumerate(texts) if t.startswith("Left")]
    right_positions = [i for i, t in enumerate(texts) if t.startswith("right")]
    # Reading order: the whole left column precedes the right one.
    assert left_positions and right_positions
    assert max(left_positions) < min(right_positions)


def test_adaptive_selection_can_be_disabled(tmp_path) -> None:
    path = _write(tmp_path, _two_column_with_wide_rows_pdf())
    extraction = PdfExtractor(adaptive=False).extract(path)
    assert extraction.parser_name == "pdfplumber"


def test_quality_score_penalizes_broken_hyphenation() -> None:
    clean = _extraction(["infor-", "mation is preserved", "and more text follows"])
    broken = _extraction(["infor-", "MATION is scrambled", "and more text follows"])
    assert extraction_quality(broken).score > extraction_quality(clean).score


def test_quality_score_penalizes_failed_pages() -> None:
    failed = _extraction(["Some text"], warnings=["page_2_extraction_failed"])
    clean = _extraction(["Some text"])
    assert extraction_quality(failed).score > extraction_quality(clean).score


def test_quality_score_penalizes_stray_margin_characters() -> None:
    extraction = _extraction(["Body line with real words", "J", "V", "C"])
    extraction.pages[0].lines[1].x0 = 16.0
    extraction.pages[0].lines[1].x1 = 30.0
    extraction.pages[0].lines[2].x0 = 16.0
    extraction.pages[0].lines[2].x1 = 30.0
    extraction.pages[0].lines[3].x0 = 16.0
    extraction.pages[0].lines[3].x1 = 30.0
    clean = _extraction(["Body line with real words"])
    assert extraction_quality(extraction).score > extraction_quality(clean).score


def test_marginal_improvement_keeps_the_primary_parser() -> None:
    # A tie or a small improvement is not enough: pdfplumber's coordinates are
    # worth keeping when the prose is about as good.
    primary = extraction_quality(_extraction(["infor-", "MATION is scrambled"]))
    nearly = extraction_quality(_extraction(["infor-", "Mation is scrambled"]))
    assert not _prefer_secondary(primary, nearly)


def test_clear_improvement_prefers_the_secondary_parser() -> None:
    primary = extraction_quality(_extraction(["infor-", "MATION is scrambled"]))
    secondary = extraction_quality(_extraction(["information is preserved"]))
    assert _prefer_secondary(primary, secondary)


def test_secondary_failure_keeps_primary_text() -> None:
    def working_primary(path: str, max_pages: int | None) -> RawExtraction:
        return _extraction(["infor-", "MATION is scrambled"])

    def broken_secondary(path: str, max_pages: int | None) -> RawExtraction:
        raise RuntimeError("secondary parser exploded")

    extraction = PdfExtractor(
        primary=working_primary, fallback=broken_secondary
    ).extract("ignored.pdf")
    assert extraction.parser_name == "stub"
    assert extraction.pages[0].lines
    assert any("secondary_parser_failed" in w for w in extraction.warnings)


def test_secondary_without_text_keeps_primary_text() -> None:
    def working_primary(path: str, max_pages: int | None) -> RawExtraction:
        return _extraction(["infor-", "MATION is scrambled"])

    def empty_secondary(path: str, max_pages: int | None) -> RawExtraction:
        return RawExtraction(pages=[], parser_name="empty", parser_version="1")

    extraction = PdfExtractor(
        primary=working_primary, fallback=empty_secondary
    ).extract("ignored.pdf")
    assert extraction.parser_name == "stub"
    assert extraction.pages[0].lines


# -- fair comparison: shared signals, coverage, persisted reasons ------------


def _quality(lines: list[str]) -> object:
    return extraction_quality(_extraction(lines))


def test_geometry_only_defects_do_not_decide_the_comparison() -> None:
    # Identical text; only the primary (with coordinates) exhibits stray
    # margin lines.  Missing geometry in the secondary must not count as a
    # quality win.
    primary_lines = [
        "Body line with several words in it",
        "J",
        "V",
        "Body continues here",
    ]
    primary = _extraction(primary_lines)
    secondary = _extraction(primary_lines)
    for line in primary.pages[0].lines[1:3]:
        line.x0, line.x1 = 16.0, 30.0
    # pypdf-style lines are full width.
    for line in secondary.pages[0].lines:
        line.x0, line.x1 = 0.0, 612.0
    assert not _prefer_secondary(
        extraction_quality(primary), extraction_quality(secondary)
    )


def test_tiny_hyphen_samples_are_shrunk() -> None:
    one_bad = extraction_quality(_extraction(["infor-", "MATION is scrambled"]))
    many_bad = extraction_quality(_extraction(["infor-", "MATION is scrambled"] * 20))
    # One pair out of one must not score like a systematic defect.
    assert one_bad.signals["bad_hyphen_ratio"] < 0.5
    assert many_bad.signals["bad_hyphen_ratio"] > one_bad.signals["bad_hyphen_ratio"]


def test_scoring_agrees_with_preprocessing_on_hyphen_compounds() -> None:
    # Scoring mirror of hyphen_join_mode: capitalised fragments are legit
    # compounds, lower-case fragment + all-caps continuation is broken.
    legit = extraction_quality(
        _extraction(["New-", "York style layout here", "English-", "to-German task"])
    )
    assert legit.signals["bad_hyphen_ratio"] == 0.0
    broken = extraction_quality(_extraction(["infor-", "MATION is scrambled"]))
    assert broken.signals["bad_hyphen_ratio"] > 0.0


def test_legitimate_model_compound_hyphens_are_not_bad() -> None:
    extraction = _extraction(
        [
            "Tolstikhin et al. construct a MLP-",
            "Mixer model by stacking layers",
            "We compare the proposed PyramidTNT-",
            "S and PyramidTNT-M with others",
        ]
    )
    quality = extraction_quality(extraction)
    assert quality.signals["bad_hyphen_ratio"] < 0.1


def test_coverage_gate_blocks_content_losing_secondary() -> None:
    from rag.ingestion.pdf import ExtractionQuality

    primary = ExtractionQuality(
        score=2.0,
        signals={"broken_continuity_ratio": 0.5},
        char_count=100_000,
    )
    losing = ExtractionQuality(
        score=0.5,
        signals={"broken_continuity_ratio": 0.1},
        char_count=50_000,
    )
    assert not _prefer_secondary(primary, losing)
    keeping = ExtractionQuality(
        score=0.5,
        signals={"broken_continuity_ratio": 0.1},
        char_count=98_000,
    )
    assert _prefer_secondary(primary, keeping)


def test_comparison_warning_persists_scores() -> None:
    def working_primary(path: str, max_pages: int | None) -> RawExtraction:
        return _extraction(["infor-", "MATION is scrambled with trailing words here"])

    def clean_secondary(path: str, max_pages: int | None) -> RawExtraction:
        result = _extraction(["information is preserved with trailing words here"])
        result.parser_name = "pypdf"
        return result

    extraction = PdfExtractor(
        primary=working_primary, fallback=clean_secondary
    ).extract("ignored.pdf")
    assert any("adaptive_parser_comparison:" in w for w in extraction.warnings)
    assert any("decision=secondary" in w for w in extraction.warnings)
    assert any("shared_primary=" in w for w in extraction.warnings)


def test_secondary_encrypted_error_keeps_usable_primary() -> None:
    def working_primary(path: str, max_pages: int | None) -> RawExtraction:
        return _extraction(["infor-", "MATION is scrambled"])

    def encrypted_secondary(path: str, max_pages: int | None) -> RawExtraction:
        raise ValueError("File has not been decrypted: password required")

    extraction = PdfExtractor(
        primary=working_primary, fallback=encrypted_secondary
    ).extract("ignored.pdf")
    assert extraction.parser_name == "stub"
    assert extraction.pages[0].lines


def test_tiny_document_under_1000_chars_still_switches_when_degraded() -> None:
    # Coverage gating must not block selection on very small documents, but
    # the shared-signal comparison still applies.
    broken_lines = ["infor-", "MATION is scrambled and the sentence continues"] * 6
    total_chars = sum(len(line) for line in broken_lines)
    assert total_chars < 1000

    def working_primary(path: str, max_pages: int | None) -> RawExtraction:
        return _extraction(broken_lines)

    def clean_secondary(path: str, max_pages: int | None) -> RawExtraction:
        result = _extraction(
            ["information is preserved and the sentence continues"] * 6
        )
        result.parser_name = "pypdf"
        return result

    extraction = PdfExtractor(
        primary=working_primary, fallback=clean_secondary
    ).extract("ignored.pdf")
    assert extraction.parser_name == "pypdf"
    assert any("decision=secondary" in w for w in extraction.warnings)


def test_tiny_clean_document_keeps_primary_without_fallback() -> None:
    calls: list[str] = []

    def working_primary(path: str, max_pages: int | None) -> RawExtraction:
        return _extraction(["information is preserved and readable here."])

    def recording_secondary(path: str, max_pages: int | None) -> RawExtraction:
        calls.append("called")
        return _extraction(["information is preserved and readable here."])

    extraction = PdfExtractor(
        primary=working_primary, fallback=recording_secondary
    ).extract("ignored.pdf")
    assert extraction.parser_name == "stub"
    assert calls == []
