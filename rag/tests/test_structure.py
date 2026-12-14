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


# -- heading detection without font metadata (pypdf) -----------------------


def test_table_rows_are_not_headings_without_font_metadata() -> None:
    from rag.ingestion.structure import _is_heading

    for row in (
        "AS-MLP-T [18] 28 4.4 862 81.3",
        "Swin-T [22] 29 4.5 755 81.3",
        "ResNet-50 [13, 38] 25.6 4.1 1226 79.1",
        "TNT-S [11] 23.8 5.2 428 81.5",
    ):
        assert not _is_heading(row, 0.0, 0.0, False, has_font_metadata=False), row


def test_legitimate_numbered_headings_survive_without_font_metadata() -> None:
    from rag.ingestion.structure import _is_heading

    for title in (
        "1. Introduction",
        "2. Related Work",
        "3. Method",
        "4.1. Image Classification",
        "3.2 Attention",
        "3.2.1 Scaled Dot-Product Attention",
    ):
        assert _is_heading(title, 0.0, 0.0, False, has_font_metadata=False), title


def test_all_caps_headings_without_font_metadata() -> None:
    from rag.ingestion.structure import _is_heading

    assert _is_heading("ACKNOWLEDGEMENTS", 0.0, 0.0, False, has_font_metadata=False)
    assert _is_heading("APPENDIX A", 0.0, 0.0, False, has_font_metadata=False)
    # Table headers, citation tails and label soups are not headings.
    assert not _is_heading("EN-DE EN-FR", 0.0, 0.0, False, has_font_metadata=False)
    assert not _is_heading(
        "ICCV , 2021. 1, 2, 3, 4", 0.0, 0.0, False, has_font_metadata=False
    )
    assert not _is_heading("H × W H × W", 0.0, 0.0, False, has_font_metadata=False)


def test_numbered_list_items_are_not_headings() -> None:
    from rag.ingestion.structure import _is_heading

    assert not _is_heading(
        "1) pyramid architecture, and", 10.0, 10.0, True, has_font_metadata=True
    )
    assert not _is_heading(
        "2) convolutional stem.", 10.0, 10.0, True, has_font_metadata=True
    )


def _pypdf_like_extraction(lines_per_page: list[list[str]]):
    """Lines without size/bold metadata, as the pypdf parser produces them."""

    from rag.ingestion.types import Line, PageText, RawExtraction

    return RawExtraction(
        pages=[
            PageText(
                number=number,
                width=612.0,
                height=792.0,
                lines=[
                    Line(text=text, page=number, x0=0.0, x1=612.0, top=index * 12.0)
                    for index, text in enumerate(lines)
                ],
            )
            for number, lines in enumerate(lines_per_page, start=1)
        ],
        parser_name="pypdf",
        parser_version="7.3.1",
        warnings=[],
    )


def test_pyramidtnt_table_rows_do_not_become_sections() -> None:
    """Regression: all-caps table rows were parsed as level-1 headings."""

    from rag.ingestion.structure import build_structured_document

    extraction = _pypdf_like_extraction(
        [
            [
                "PyramidTNT: Improved Transformer-in-Transformer Baselines",
                "Abstract",
                "Transformer networks have achieved great progress for",
                "1. Introduction",
                "Vision transformer is providing a new type of neural net-",
                "4. Experiment",
                "4.1. Image Classification",
                "Model Params FLOPs Throughput Top-1",
                "AS-MLP-T [18] 28 4.4 862 81.3",
                "AS-MLP-S [18] 50 8.5 473 83.1",
                "TNT-S [11] 23.8 5.2 428 81.5",
                "4.2. Object Detection",
                "Backbone Mask R-CNN 3× Cascade Mask R-CNN 3×",
                "References",
            ]
        ]
    )
    document = build_structured_document(extraction)
    titles = [section.title for section in document.sections]
    assert "1. Introduction" in titles
    assert "4. Experiment" in titles
    assert "4.1. Image Classification" in titles
    assert "4.2. Object Detection" in titles
    assert "References" in titles
    assert not any("AS-MLP" in title or "TNT-S" in title for title in titles)


def test_front_matter_before_the_abstract_is_not_a_section() -> None:
    from rag.ingestion.structure import build_structured_document

    extraction = _pypdf_like_extraction(
        [
            [
                "PyramidTNT: Improved Transformer-in-Transformer Baselines",
                "KAI HAN, Jianyuan Guo",
                "HUAWEI NOAH'S ARK LAB",
                "Abstract",
                "Transformer networks have achieved great progress.",
                "1. Introduction",
                "Vision transformer is providing a new type of network.",
            ]
        ]
    )
    document = build_structured_document(extraction)
    titles = [section.title for section in document.sections]
    assert titles[0] == "Abstract"
    assert "KAI HAN, Jianyuan Guo" not in titles
    assert "HUAWEI NOAH'S ARK LAB" not in titles


def test_document_without_structural_headings_keeps_its_sections() -> None:
    """The front-matter rule must not swallow the only headings of a paper."""

    from rag.ingestion.structure import build_structured_document

    extraction = _pypdf_like_extraction(
        [
            [
                "METHOD",
                "We describe the method in detail.",
                "RESULTS",
                "The results are strong.",
            ]
        ]
    )
    document = build_structured_document(extraction)
    titles = [section.title for section in document.sections]
    assert "METHOD" in titles
    assert "RESULTS" in titles


def test_arxiv_stamp_and_page_numbers_are_removed_from_text() -> None:
    from rag.ingestion.structure import build_structured_document

    extraction = _pypdf_like_extraction(
        [
            [
                "1. Introduction",
                "Body text of the introduction.",
                "arXiv:2201.00978v1 [cs.CV] 4 Jan 2022",
                "1",
            ]
        ]
    )
    document = build_structured_document(extraction)
    assert "arXiv:2201.00978v1" not in document.text
    assert document.blocks[-1].text != "1"


def test_compound_hyphenated_line_break_is_preserved(tmp_path) -> None:
    from rag.ingestion.pdf import PdfExtractor
    from rag.ingestion.structure import build_structured_document
    from rag.tests.pdf_factory import simple_text_pdf

    path = tmp_path / "compound.pdf"
    path.write_bytes(
        simple_text_pdf(["a state-of-", "the-art method and a hyphen-", "ated word."])
    )
    document = build_structured_document(PdfExtractor().extract(str(path)))
    # A compound keeps its hyphen (contiguous, no line break); a broken word
    # is joined without its hyphen.
    assert "state-of-the-art" in document.text
    assert "state-ofthe-art" not in document.text
    assert "hyphenated" in document.text


# -- orphan prevention, caps headings, context guards ------------------------
# Regression coverage for the C1/C2/C3/C8 review findings: no body prose may
# be orphaned before the first section, and caps/table-header handling must
# work on both the font-metadata and no-font paths.


def _chunks_of(document):
    from rag.ingestion.chunking import SectionAwareChunker

    return SectionAwareChunker().chunk(document)


def test_unnumbered_first_section_body_stays_retrievable() -> None:
    extraction = _pypdf_like_extraction(
        [
            [
                "MOTIVATION",
                "Motivationunique sentence about why this problem matters today.",
                "1. Introduction",
                "Introductionunique sentence here.",
            ]
        ]
    )
    document = build_structured_document(extraction)
    titles = [section.title for section in document.sections]
    assert "MOTIVATION" in titles
    assert any("Motivationunique" in chunk.text for chunk in _chunks_of(document))


def test_inline_abstract_without_heading_is_chunked_and_extracted() -> None:
    extraction = _pypdf_like_extraction(
        [
            [
                "Some Title Here",
                "Author One Author Two",
                "Abstract-We propose a novel approachunique to the problem.",
                "More abstractunique sentence continues here.",
                "1. Introduction",
                "Introunique body sentence.",
            ]
        ]
    )
    document = build_structured_document(extraction)
    assert document.abstract is not None
    assert document.abstract.startswith("We propose a novel approachunique")
    assert any("abstractunique" in chunk.text for chunk in _chunks_of(document))


def test_substantive_prose_before_first_heading_is_not_orphaned() -> None:
    long_sentence = (
        "This opening paragraphunique explains the setting of the work in "
        "detail and states the main claims of the paper clearly."
    )
    extraction = _pypdf_like_extraction(
        [[long_sentence, "1. Introduction", "Introunique body sentence."]]
    )
    document = build_structured_document(extraction)
    assert any(
        "opening paragraphunique" in chunk.text for chunk in _chunks_of(document)
    )


def test_same_size_caps_heading_with_font_metadata_is_a_section() -> None:
    from rag.ingestion.structure import _is_heading

    # Same size as body, not bold: previously a heading, lost when caps was
    # gated on missing font metadata.
    assert _is_heading("MOTIVATION", 10.0, 10.0, False, has_font_metadata=True)
    assert _is_heading(
        "CHAPTER 1 INTRODUCTION", 0.0, 0.0, False, has_font_metadata=False
    )
    assert not _is_heading(
        "ICCV , 2021. 1, 2, 3, 4", 0.0, 0.0, False, has_font_metadata=False
    )


def test_caps_table_header_followed_by_rows_is_not_a_section() -> None:
    extraction = _pypdf_like_extraction(
        [
            [
                "1. Experiments",
                "We evaluateunique on benchmarks.",
                "MODEL PARAMS FLOPS THROUGHPUT",
                "ResNet model 25.6 4.1 1226 79.1",
                "TNT model 23.8 5.2 428 81.5",
            ]
        ]
    )
    document = build_structured_document(extraction)
    titles = [section.title for section in document.sections]
    assert titles == ["1. Experiments"]


def test_numbered_list_item_continued_by_lowercase_is_not_a_heading() -> None:
    extraction = _pypdf_like_extraction(
        [
            [
                "1. Introduction",
                "We use three components in the system.",
                "1. The model learns representations",
                "that map inputs to outputs effectively.",
                "2. Method",
                "Methodunique body sentence.",
            ]
        ]
    )
    document = build_structured_document(extraction)
    titles = [section.title for section in document.sections]
    assert "1. The model learns representations" not in titles
    assert "2. Method" in titles


def test_abstract_caption_abbreviation_does_not_end_caption() -> None:
    extraction = _pypdf_like_extraction(
        [
            [
                "Abstract",
                "We propose approachunique here.",
                "Figure 1: Results as shown in Fig.",
                "3 of the paper for the main experiment setup.",
                "Secondabstractunique sentence follows.",
                "1. Introduction",
                "Intro bodyunique.",
            ]
        ]
    )
    document = build_structured_document(extraction)
    assert document.abstract is not None
    assert "3 of the paper" not in document.abstract
    assert "Secondabstractunique" in document.abstract


def test_arxiv_stamp_date_variants_are_removed() -> None:
    extraction = _pypdf_like_extraction(
        [
            [
                "1. Introduction",
                "Body textunique here.",
                "arXiv:2201.00978v2 [cs.CV] Jan 4, 2022",
            ]
        ]
    )
    document = build_structured_document(extraction)
    assert "arXiv:2201" not in document.text


def test_front_matter_excludes_author_metadata_but_keeps_short_prose() -> None:
    extraction = _pypdf_like_extraction(
        [
            [
                "A Study of Things",
                "Kai Han, Jianyuan Guo",
                "Huawei Noah's Ark Lab",
                "{kai.han,jianyuan.guo}@huawei.com",
                "We study this problem.",
                "and evaluate it thoroughly here.",
                "1. Introduction",
                "Introunique body sentence.",
            ]
        ]
    )
    document = build_structured_document(extraction)
    titles = [section.title for section in document.sections]
    assert "Front Matter" in titles
    chunks = _chunks_of(document)
    chunk_text = "\n".join(chunk.text for chunk in chunks)
    # Short substantive prose (< 80 chars per line) is preserved…
    assert "We study this problem." in chunk_text
    assert "evaluate it thoroughly" in chunk_text
    # …while author metadata is not assigned to Front Matter or chunked.
    assert "@huawei.com" not in chunk_text
    assert "Kai Han" not in chunk_text
    metadata_blocks = [
        block
        for block in document.blocks
        if "Kai Han" in block.text or "@huawei" in block.text
    ]
    assert metadata_blocks
    assert all(not block.section_path for block in metadata_blocks)
    front_matter_chunks = [
        chunk for chunk in chunks if chunk.section_path == "Front Matter"
    ]
    assert front_matter_chunks
    assert all(
        "Kai Han" not in chunk.text and "@" not in chunk.text
        for chunk in front_matter_chunks
    )
