from __future__ import annotations

from rag.ingestion.pdf import PdfExtractor
from rag.ingestion.structure import build_structured_document
from rag.tests.pdf_factory import build_pdf, sample_paper_pdf


def _structure(tmp_path, data: bytes):
    path = tmp_path / "paper.pdf"
    path.write_bytes(data)
    extraction = PdfExtractor().extract(str(path))
    return build_structured_document(extraction)


def test_sections_abstract_and_references_are_identified(tmp_path) -> None:
    document = _structure(tmp_path, sample_paper_pdf())
    titles = [section.title for section in document.sections]
    assert "Abstract" in titles
    assert "1 Introduction" in titles
    assert "2 Method" in titles
    assert "2.1 Chunking" in titles
    assert "References" in titles
    assert document.abstract
    assert document.abstract.startswith("We present a deterministic")
    assert len(document.references) == 2
    assert document.references[0].startswith("[1] A. Author.")


def test_nested_section_paths(tmp_path) -> None:
    document = _structure(tmp_path, sample_paper_pdf())
    paths = [section.path for section in document.sections]
    assert "2 Method > 2.1 Chunking" in paths


def test_block_offsets_slice_the_document_text(tmp_path) -> None:
    document = _structure(tmp_path, sample_paper_pdf())
    for block in document.blocks:
        assert document.text[block.char_start : block.char_end] == block.text
    assert document.blocks[0].page == 1
    assert document.blocks[-1].page == 2


def test_reference_blocks_are_separated_from_body(tmp_path) -> None:
    document = _structure(tmp_path, sample_paper_pdf())
    reference_blocks = [
        block for block in document.blocks if block.block_type == "reference"
    ]
    assert reference_blocks
    assert all("[1]" in block.text or "[2]" in block.text for block in reference_blocks)


def test_repeated_headers_and_page_numbers_are_removed(tmp_path) -> None:
    pages = []
    for number in range(1, 4):
        pages.append(
            [
                (72, 760, "Preprint under review"),
                (72, 720, f"Body text for page {number} with enough content."),
                (300, 40, str(number)),
            ]
        )
    document = _structure(tmp_path, build_pdf(pages))
    assert "Preprint under review" not in document.text
    assert all(block.text.strip() not in {"1", "2", "3"} for block in document.blocks)
    assert "removed_repeated_headers_footers" in document.warnings


def test_two_column_paper_still_builds_sections(tmp_path) -> None:
    page = []
    page.append((72, 740, "1 Introduction", 14))
    for index in range(5):
        page.append((72, 720 - index * 16, f"Left body line {index}."))
        page.append((320, 720 - index * 16, f"Right body line {index}."))
    document = _structure(tmp_path, build_pdf([page]))
    assert any(section.title == "1 Introduction" for section in document.sections)
    assert "Left body line 0." in document.text
    assert "Right body line 0." in document.text
