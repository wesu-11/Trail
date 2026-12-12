"""Tiny hand-built PDF fixtures.

Generating PDFs in the test suite keeps it fully offline and lets each test control
layout (columns, page numbers, hyphenated line breaks, empty pages).  Only the
subset of PDF needed for text extraction is emitted.
"""

from __future__ import annotations

LINE = tuple[float, float, str] | tuple[float, float, str, float]


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _content_stream(lines: list[LINE]) -> bytes:
    parts = ["BT"]
    for line in lines:
        x, y, text = line[0], line[1], line[2]
        size = line[3] if len(line) > 3 else 10
        parts.append(f"/F1 {size} Tf")
        parts.append(f"1 0 0 1 {x} {y} Tm")
        parts.append(f"({_escape(text)}) Tj")
    parts.append("ET")
    return "\n".join(parts).encode("latin-1")


def build_pdf(
    pages: list[list[LINE]],
    *,
    width: int = 612,
    height: int = 792,
) -> bytes:
    page_ids = [3 + 2 * index for index in range(len(pages))]
    font_id = 3 + 2 * len(pages)
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            "<< /Type /Pages /Kids ["
            + " ".join(f"{page_id} 0 R" for page_id in page_ids)
            + f"] /Count {len(pages)} >>"
        ).encode("latin-1"),
    ]
    for index, lines in enumerate(pages):
        page_id = page_ids[index]
        content_id = page_id + 1
        stream = _content_stream(lines)
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("latin-1")
        )
        objects.append(
            b"<< /Length "
            + str(len(stream)).encode("latin-1")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding >>"
    )

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n"
    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode("latin-1")
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("latin-1")
    return bytes(output)


def simple_text_pdf(*page_texts: list[str]) -> bytes:
    pages = []
    for texts in page_texts:
        lines: list[LINE] = []
        y = 720.0
        for text in texts:
            lines.append((72.0, y, text))
            y -= 16
        pages.append(lines)
    return build_pdf(pages)


def sample_paper_pdf() -> bytes:
    """A small multi-section paper with abstract, sections and references."""

    page_one = [
        (72, 730, "A Study of Trail Ingestion", 18),
        (72, 700, "Abstract", 14),
        (
            72,
            682,
            "We present a deterministic ingestion pipeline for academic PDFs. "
            "The pipeline extracts text, preserves page references and builds",
        ),
        (
            72,
            666,
            "section-aware chunks for retrieval. Experiments show that careful "
            "normalization keeps mathematical notation intact while removing",
        ),
        (72, 650, "repeated headers and footers from the extracted document."),
        (72, 620, "1 Introduction", 14),
        (
            72,
            602,
            "Academic papers are distributed as PDFs with two-column layouts, "
            "ligatures and hyphenated line breaks. A robust ingestion stage is",
        ),
        (
            72,
            586,
            "therefore essential. Our approach is conservative: we clean only "
            "obvious artifacts and never rewrite the evidence text.",
        ),
    ]
    page_two = [
        (72, 730, "2 Method", 14),
        (
            72,
            712,
            "We download the public PDF, extract page-aware lines and detect "
            "repeated headers. Headings are identified with numbering and font",
        ),
        (72, 696, "size heuristics before the section tree is assembled."),
        (72, 676, "2.1 Chunking", 12),
        (
            72,
            658,
            "Each section is split on sentence boundaries up to a token limit. "
            "Ten percent overlap keeps context across adjacent chunks and the",
        ),
        (72, 642, "abstract is always kept as its own chunk."),
        (72, 612, "References", 14),
        (72, 594, "[1] A. Author. A paper about PDFs. Journal, 2020."),
        (72, 578, "[2] B. Writer. Another paper about retrieval. Conf, 2021."),
    ]
    return build_pdf([page_one, page_two])
