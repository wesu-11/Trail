"""Regression tests against the actual PyramidTNT and Attention PDFs.

The PDFs themselves are not committed or redistributed: only the checksum
manifest (``fixtures/papers/SHA256SUMS``) and its README are in the
repository, and the PDF files are gitignored.  Resolution order:
``$TRAIL_TEST_PAPERS_DIR``, a locally present copy in ``fixtures/papers/``,
the local gitignored ``data/`` directory, then a download from the documented
arXiv URL into a fresh temporary directory.  Every copy — local or
downloaded — is verified against the committed manifest before use, and any
failure to obtain a verified copy is a test failure: these tests must never
silently skip.  They pin the end-to-end behaviour that synthetic fixtures
cannot: adaptive parser selection with persisted scores, section structure,
dehyphenation of real broken words, table preservation, chunk
slice/token invariants, and citation spans.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from functools import cache
from pathlib import Path

import httpx
import pytest

from rag.ingestion.chunking import SectionAwareChunker
from rag.ingestion.pdf import PdfExtractor
from rag.ingestion.structure import build_structured_document

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parents[1]
_FIXTURES_DIR = _TESTS_DIR / "fixtures" / "papers"
_DATA_DIR = _REPO_ROOT / "data"

# filename -> arXiv id (provenance); checksums come from the committed
# SHA256SUMS manifest, which is the single source of truth.
_ARXIV_IDS = {
    "2201.00978.pdf": "2201.00978",
    "1706.03762.pdf": "1706.03762",
}
_MANIFEST = _FIXTURES_DIR / "SHA256SUMS"
_DOWNLOAD_DIR: Path | None = None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_manifest() -> dict[str, str]:
    """Parse the committed ``SHA256SUMS`` manifest (filename -> SHA-256)."""

    if not _MANIFEST.exists():
        pytest.fail(f"real-paper checksum manifest is missing: {_MANIFEST}")
    manifest: dict[str, str] = {}
    for line in _MANIFEST.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            manifest[parts[1]] = parts[0]
    missing = [name for name in _ARXIV_IDS if name not in manifest]
    if missing:
        pytest.fail(
            f"real-paper checksum manifest {_MANIFEST} is missing entries "
            f"for {missing}; refusing to run against unverified fixtures"
        )
    return manifest


def _verify_checksum(path: Path, expected_sha: str, origin: str) -> None:
    actual = _sha256(path)
    if actual != expected_sha:
        pytest.fail(
            f"real-paper fixture {path} ({origin}) failed checksum: "
            f"expected {expected_sha}, got {actual}"
        )


def _download_dir() -> Path:
    """A fresh temporary directory for this process (never a shared cache)."""

    global _DOWNLOAD_DIR
    if _DOWNLOAD_DIR is None:
        _DOWNLOAD_DIR = Path(tempfile.mkdtemp(prefix="trail-test-papers-"))
    return _DOWNLOAD_DIR


@cache
def _paper_path(filename: str) -> Path:
    arxiv_id = _ARXIV_IDS[filename]
    expected_sha = _load_manifest()[filename]
    candidates: list[Path] = []
    override = os.environ.get("TRAIL_TEST_PAPERS_DIR")
    if override:
        candidates.append(Path(override) / filename)
    candidates += [_FIXTURES_DIR / filename, _DATA_DIR / filename]
    for candidate in candidates:
        if candidate.exists():
            _verify_checksum(candidate, expected_sha, "local copy")
            return candidate
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    try:
        response = httpx.get(
            url,
            follow_redirects=True,
            timeout=120.0,
            headers={"User-Agent": "Trail/0.1 (regression tests)"},
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        pytest.fail(
            f"real-paper fixture {filename} is missing locally and download "
            f"from {url} failed: {exc}"
        )
    downloaded = _download_dir() / filename
    downloaded.write_bytes(response.content)
    _verify_checksum(downloaded, expected_sha, f"downloaded from {url}")
    return downloaded


PYRAMIDTNT = _paper_path("2201.00978.pdf")
ATTENTION = _paper_path("1706.03762.pdf")


@pytest.fixture(scope="module")
def pyramidtnt():
    extraction = PdfExtractor().extract(str(PYRAMIDTNT))
    document = build_structured_document(extraction)
    chunks = SectionAwareChunker().chunk(document)
    return extraction, document, chunks


@pytest.fixture(scope="module")
def attention():
    extraction = PdfExtractor().extract(str(ATTENTION))
    document = build_structured_document(extraction)
    chunks = SectionAwareChunker().chunk(document)
    return extraction, document, chunks


def _assert_chunk_invariants(document, chunks) -> None:
    assert chunks
    for chunk in chunks:
        assert document.text[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.text.strip()
        assert chunk.token_count <= 254


def test_pyramidtnt_adaptive_selection_is_recorded(pyramidtnt) -> None:
    extraction, _, _ = pyramidtnt
    assert extraction.parser_name == "pypdf"
    assert any(
        w == "adaptive_parser_selection:pdfplumber->pypdf" for w in extraction.warnings
    )
    comparison = next(
        w for w in extraction.warnings if w.startswith("adaptive_parser_comparison:")
    )
    assert "decision=secondary" in comparison
    assert "coverage=0.9" in comparison


def test_pyramidtnt_structure_and_abstract(pyramidtnt) -> None:
    _, document, _ = pyramidtnt
    assert [section.title for section in document.sections] == [
        "Abstract",
        "1. Introduction",
        "2. Related Work",
        "3. Method",
        "4. Experiment",
        "4.1. Image Classification",
        "4.2. Object Detection",
        "References",
    ]
    assert document.abstract is not None
    assert document.abstract.startswith(
        "Transformer networks have achieved great progress for computer vision"
    )
    # No interleaved-column garbage in the abstract.
    assert "trans- 4 former" not in document.abstract
    assert "arXiv:2201.00978v" not in document.text
    # Table rows never became sections.
    assert not any(
        marker in section.title
        for section in document.sections
        for marker in ("AS-MLP", "TNT-S", "Swin-T")
    )


def test_pyramidtnt_dehyphenation_joins_real_broken_words(pyramidtnt) -> None:
    _, document, _ = pyramidtnt
    # Words broken across lines in this paper, including punctuation-carrying
    # and capitalised continuations, are contiguous in the chosen text.
    assert "detection," in document.text
    assert "architectures." in document.text
    assert "representations," in document.text
    assert "RetinaNet" in document.text
    assert not re.search(r"[A-Za-z]-\n", document.text)
    assert not re.search(r"[A-Za-z]-$", document.text, re.MULTILINE)


def test_pyramidtnt_chunks_and_tables(pyramidtnt) -> None:
    _, document, chunks = pyramidtnt
    _assert_chunk_invariants(document, chunks)
    lines = set(document.text.splitlines())
    # Table rows survive as whole lines and live in chunks.
    assert "AS-MLP-T [18] 28 4.4 862 81.3" in lines
    assert "PyramidTNT-S 32.0 3.3 721 82.0" in lines
    assert any("AS-MLP-T" in chunk.text for chunk in chunks)
    # The classification table's header is preserved somewhere in chunks.
    assert any("Model Params FLOPs Throughput" in chunk.text for chunk in chunks)
    # Header-less continuation rows are flagged, and the flag is meaningful:
    # every purely-row chunk carries it.
    from rag.ingestion.chunking import _looks_like_table_row

    assert any(
        chunk.quality_flags and chunk.quality_flags.get("table_fragment")
        for chunk in chunks
    )
    for chunk in chunks:
        chunk_lines = [line for line in chunk.text.splitlines() if line.strip()]
        if chunk_lines and all(_looks_like_table_row(line) for line in chunk_lines):
            assert chunk.quality_flags and chunk.quality_flags.get("table_fragment")


def test_attention_adaptive_selection_and_structure(attention) -> None:
    extraction, document, chunks = attention
    # Pinned behaviour: on this paper pypdf's shared-signal score is clearly
    # better (pdfplumber interleaves appendix figure text and emits stray
    # margin characters into the abstract) and coverage is intact (0.98), so
    # the adaptive selection chooses pypdf.
    assert extraction.parser_name == "pypdf"
    assert any("adaptive_parser_comparison:" in w for w in extraction.warnings)
    titles = [section.title for section in document.sections]
    for expected in (
        "Abstract",
        "1 Introduction",
        "3.2 Attention",
        "3.2.1 Scaled Dot-Product Attention",
        "6 Results",
        "7 Conclusion",
        "References",
    ):
        assert expected in titles
    # pdfplumber-path garbage sections from rotated figure text are absent.
    assert not any("Input-Input" in title for title in titles)
    assert document.abstract is not None
    assert document.abstract.startswith("The dominant sequence transduction")
    assert "arXiv:1706.03762v" not in document.text
    _assert_chunk_invariants(document, chunks)


def test_real_chunk_citation_span_round_trip(pyramidtnt) -> None:
    from app.services.qa_service import QAService

    from rag.tests.helpers import make_chunk
    from rag.validation import TrailCitationValidator

    _, document, chunks = pyramidtnt
    chunk = next(c for c in chunks if c.section_path == "Abstract")
    # The model quotes with a space where the source has a line break; the
    # validator's canonical matching must still locate the exact source span.
    quote = (
        "Transformer networks have achieved great progress for computer vision tasks."
    )
    assert quote.replace("for computer", "for\ncomputer") in chunk.text
    retrieved = make_chunk(text=chunk.text)
    retrieved.char_start = chunk.char_start
    result = TrailCitationValidator().validate(
        {
            "answer": "Networks progress.",
            "claims": [
                {
                    "text": quote,
                    "chunk_id": str(retrieved.chunk_id),
                    "quote": quote,
                }
            ],
            "insufficient_evidence": False,
            "reason": None,
        },
        [retrieved],
    )
    assert result.verification_status == "verified"
    citation = result.citations[0]
    # Validator spans are chunk-relative and slice the chunk exactly.
    assert citation.char_start is not None and citation.char_end is not None
    assert chunk.text[citation.char_start : citation.char_end] == citation.quote
    # The backend converts to document offsets for persistence/API.
    service = QAService.__new__(QAService)
    located = service._locate_citation(citation, retrieved)
    assert located.char_start == chunk.char_start + citation.char_start
    assert located.char_end == chunk.char_start + citation.char_end
    assert document.text[located.char_start : located.char_end] == citation.quote


def test_committed_manifest_covers_both_papers() -> None:
    manifest = _load_manifest()
    assert set(manifest) == set(_ARXIV_IDS)
    for sha in manifest.values():
        assert re.fullmatch(r"[0-9a-f]{64}", sha)


def test_checksum_mismatch_fails_loudly(tmp_path) -> None:
    from _pytest.outcomes import Failed

    bogus = tmp_path / "1706.03762.pdf"
    bogus.write_bytes(b"not the paper")
    with pytest.raises(Failed):
        _verify_checksum(bogus, "0" * 64, "test")
