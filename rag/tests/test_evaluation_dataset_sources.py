import hashlib
from pathlib import Path

from rag.evaluation import load_cases
from rag.ingestion.config import IngestionConfig
from rag.ingestion.pdf import PdfExtractor
from rag.ingestion.structure import build_structured_document

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PDF_BY_ID = {
    "2401.00001": REPOSITORY_ROOT / "data/2401.00001.pdf",
    "2504.01346": REPOSITORY_ROOT / "backend/data/2504.01346.pdf",
    "2511.22858": REPOSITORY_ROOT / "backend/data/2511.22858.pdf",
}


def test_all_provisional_source_quotes_match_pdf_offsets_and_pages():
    cases = load_cases(REPOSITORY_ROOT / "rag/evaluation_dataset.json")
    documents = {}
    assert len(cases) == 36
    assert {case.paper_id for case in cases} == set(PDF_BY_ID)
    for case in cases:
        path = PDF_BY_ID[case.paper_id]
        if case.paper_id not in documents:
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
        block = next(b for b in document.blocks if b.char_start <= start < b.char_end)
        assert block.section_path == evidence["section"]
        assert evidence["status"] == "needs_review"
