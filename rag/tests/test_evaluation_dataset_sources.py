"""Provisional evaluation-dataset source quotes against the real arXiv PDFs.

The PDFs themselves are not committed: each paper is resolved from a local
gitignored copy when one is present (``data/<id>.pdf`` for 2401.00001 and
``backend/data/<id>.pdf`` for the other two), and otherwise downloaded from
arXiv into a fresh temporary directory.  Every copy -- local or downloaded --
is verified against the SHA-256 recorded in the evaluation dataset's
``source_evidence`` for that paper before it is processed, and any download
or checksum failure fails the test loudly: these tests must never silently
skip or run against unverified fixtures.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import httpx
import pytest

from rag.evaluation import load_cases
from rag.ingestion.config import IngestionConfig
from rag.ingestion.pdf import PdfExtractor
from rag.ingestion.structure import build_structured_document

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = REPOSITORY_ROOT / "rag/evaluation_dataset.json"
_LOCAL_PDF_BY_ID = {
    "2401.00001": REPOSITORY_ROOT / "data/2401.00001.pdf",
    "2504.01346": REPOSITORY_ROOT / "backend/data/2504.01346.pdf",
    "2511.22858": REPOSITORY_ROOT / "backend/data/2511.22858.pdf",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_checksum(path: Path, expected_sha: str, origin: str) -> None:
    actual = _sha256(path)
    if actual != expected_sha:
        pytest.fail(
            f"evaluation PDF {path} ({origin}) failed checksum: "
            f"expected {expected_sha}, got {actual}"
        )


def _expected_sha256_by_paper(cases) -> dict[str, str]:
    """The SHA-256 recorded in the dataset for each paper (single source)."""

    expected: dict[str, str] = {}
    for case in cases:
        for evidence in case.source_evidence:
            sha = str(evidence.get("source_pdf_sha256") or "")
            if not sha:
                pytest.fail(
                    f"evaluation case {case.case_id!r} source evidence does "
                    f"not record a source_pdf_sha256 for paper {case.paper_id!r}"
                )
            recorded = expected.get(case.paper_id)
            if recorded is not None and recorded != sha:
                pytest.fail(
                    f"evaluation dataset records inconsistent SHA-256 values "
                    f"for paper {case.paper_id!r}: {recorded} vs {sha}"
                )
            expected[case.paper_id] = sha
    return expected


def _paper_path(paper_id: str, expected_sha: str, download_dir: Path) -> Path:
    """Verified local copy if present, else an arXiv download into ``download_dir``."""

    local = _LOCAL_PDF_BY_ID[paper_id]
    if local.exists():
        _verify_checksum(local, expected_sha, "local copy")
        return local
    url = f"https://arxiv.org/pdf/{paper_id}"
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
            f"evaluation PDF {paper_id} is missing locally and download "
            f"from {url} failed: {exc}"
        )
    downloaded = download_dir / f"{paper_id}.pdf"
    downloaded.write_bytes(response.content)
    _verify_checksum(downloaded, expected_sha, f"downloaded from {url}")
    return downloaded


def test_all_provisional_source_quotes_match_pdf_offsets_and_pages():
    cases = load_cases(DATASET_PATH)
    documents = {}
    assert len(cases) == 36
    assert {case.paper_id for case in cases} == set(_LOCAL_PDF_BY_ID)
    expected_by_paper = _expected_sha256_by_paper(cases)
    assert set(expected_by_paper) == set(_LOCAL_PDF_BY_ID)
    with tempfile.TemporaryDirectory(prefix="trail-evaluation-pdfs-") as tmp:
        download_dir = Path(tmp)
        for case in cases:
            if case.paper_id not in documents:
                path = _paper_path(
                    case.paper_id,
                    expected_by_paper[case.paper_id],
                    download_dir,
                )
                raw = PdfExtractor().extract(path)
                documents[case.paper_id] = (
                    build_structured_document(raw, IngestionConfig()),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            document, digest = documents[case.paper_id]
            assert case.annotation_status == "needs_review"
            assert case.answerability_status == "needs_review"
            assert len(case.source_evidence) == 1
            evidence = case.source_evidence[0]
            start, end = evidence["char_start"], evidence["char_end"]
            assert evidence["source_pdf_sha256"] == digest
            assert document.text[start:end] == evidence["quote"]
            assert document.page_for_offset(start) == evidence["page"]
            block = next(
                b for b in document.blocks if b.char_start <= start < b.char_end
            )
            assert block.section_path == evidence["section"]
            assert evidence["status"] == "needs_review"
