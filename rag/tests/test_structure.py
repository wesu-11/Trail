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


def test_nested_section_end_boundaries(tmp_path) -> None:
    from rag.ingestion.chunking import SectionAwareChunker

    page = [
        (72, 740, "1 Results", 14),
        (72, 720, "Results body text."),
        (72, 700, "1.1 Metrics", 12),
        (72, 680, "Metrics body text."),
        (72, 660, "1.2 Ablation", 12),
        (72, 640, "Ablation body text."),
        (72, 620, "2 Discussion", 14),
        (72, 600, "Discussion body text."),
    ]
    document = _structure(tmp_path, build_pdf([page]))
    sections = {section.title: section for section in document.sections}
    index = {block.text: position for position, block in enumerate(document.blocks)}

    assert sections["1 Results"].end == index["2 Discussion"]
    assert sections["1.1 Metrics"].end == index["1.2 Ablation"]
    assert sections["1.2 Ablation"].end == index["2 Discussion"]
    assert sections["2 Discussion"].end == len(document.blocks)

    chunks = SectionAwareChunker().chunk(document)
    texts = [chunk.text for chunk in chunks]
    assert len(texts) == len(set(texts))
    parent_chunks = [chunk for chunk in chunks if chunk.section_path == "1 Results"]
    assert any("Results body text." in chunk.text for chunk in parent_chunks)
    assert all("Metrics body text." not in chunk.text for chunk in parent_chunks)
    assert all("Ablation body text." not in chunk.text for chunk in parent_chunks)
    assert any(
        chunk.section_path == sections["1.1 Metrics"].path
        and "Metrics body text." in chunk.text
        for chunk in chunks
    )


def test_short_formula_and_label_fragments_are_not_headings(tmp_path) -> None:
    """Fragments like "QK T", "A" or "BLEU" must not become sections."""

    page = [
        (72, 720, "3.2.1 Scaled Dot-Product Attention"),
        (72, 700, "We call the operation softmax."),
        (72, 680, "QK T"),
        (72, 660, "The attention weights are normalized."),
        (72, 640, "A"),
        (72, 620, "BLEU"),
        (72, 600, "More body text follows the labels."),
    ]
    document = _structure(tmp_path, build_pdf([page]))
    titles = [section.title for section in document.sections]
    assert "3.2.1 Scaled Dot-Product Attention" in titles
    assert "QK T" not in titles
    assert "A" not in titles
    assert "BLEU" not in titles


def test_long_all_caps_heading_is_still_detected(tmp_path) -> None:
    page = [
        (72, 720, "1 Introduction"),
        (72, 700, "Body text of the introduction."),
        (72, 680, "ACKNOWLEDGEMENTS"),
        (72, 660, "Thanks to everyone."),
    ]
    document = _structure(tmp_path, build_pdf([page]))
    titles = [section.title for section in document.sections]
    assert "ACKNOWLEDGEMENTS" in titles


def _line(text: str, top: float, page: int = 4):
    from rag.ingestion.types import Line

    return Line(text=text, page=page, x0=108.0, x1=504.0, top=top, size=10.0)


def test_figure_band_interrupting_a_paragraph_is_moved_after_it():
    from rag.ingestion.structure import _defer_interleaved_figures

    lines = [
        _line("Scaled Dot-Product Attention", 70.9),
        _line("Multi-Head Attention", 70.9),
        _line(
            "Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head "
            "Attention consists of several",
            274.2,
        ),
        _line("attention layers running in parallel.", 285.1),
        _line("of the values, where the weight assigned to each value", 316.9),
        _line("query with the corresponding key.", 327.8),
        _line("3.2.1 Scaled Dot-Product Attention", 350.8),
    ]
    ordered = _defer_interleaved_figures(lines)

    # Every line is kept, only the order changes.
    assert sorted(line.text for line in ordered) == sorted(line.text for line in lines)
    texts = [line.text for line in ordered]
    assert texts[0].startswith("of the values")
    assert texts[1].startswith("query with")
    assert texts.index(
        "Figure 2: (left) Scaled Dot-Product Attention. (right) "
        "Multi-Head Attention consists of several"
    ) > texts.index("query with the corresponding key.")


def test_figure_caption_between_paragraphs_stays_in_place():
    from rag.ingestion.structure import _defer_interleaved_figures

    lines = [
        _line("Previous paragraph ends here.", 400.0, page=3),
        _line("Figure 1: The Transformer - model architecture.", 412.0, page=3),
        _line("The Transformer follows this overall architecture.", 436.5, page=3),
    ]
    assert _defer_interleaved_figures(lines) == lines
