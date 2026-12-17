from __future__ import annotations

import uuid

from sqlalchemy import delete, func, select

from app.interfaces import (
    ClaimResult,
    RetrievedChunk,
    ValidatedCitation,
    ValidationResult,
)
from app.models import Answer, Chunk, Citation, Paper
from tests.conftest import wait_for_paper
from tests.fakes import sample_paper

ASK = {"question": "What dropout rate was used?"}


def _ask(client, paper_id: str) -> dict:
    response = client.post("/api/v1/ask", json={"paper_id": paper_id, **ASK})
    assert response.status_code == 200, response.text
    return response.json()


def test_answer_is_stale_after_content_changing_reprocessing(
    client, ready_paper, bundle, db_session
):
    created = _ask(client, ready_paper["paper_id"])
    assert created["verification_status"] == "verified"

    paper_id = uuid.UUID(ready_paper["paper_id"])
    paper = db_session.get(Paper, paper_id)
    paper.status = "failed"
    bundle.ingestion.content_hash = "b" * 64
    db_session.commit()

    reprocessed = client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00001"}
    )
    assert reprocessed.status_code == 202
    settled = wait_for_paper(client, reprocessed.json()["paper_id"])
    assert settled["status"] == "ready"
    assert settled["document"]["document_id"] != ready_paper["document_id"]
    assert len(bundle.ingestion.calls) == 2

    stored = client.get(f"/api/v1/answers/{created['answer_id']}")
    assert stored.status_code == 200
    body = stored.json()
    assert body["verification_status"] == "failed"
    assert body["insufficient_evidence"] is True
    assert body["citations"] == []
    assert "answer_stale" in body["warnings"]

    db_session.expire_all()
    answer = db_session.get(Answer, uuid.UUID(created["answer_id"]))
    assert answer.verification_status == "failed"
    assert answer.answer_json["stale"] is True
    assert answer.answer_json["stale_reason"] == "paper_reprocessed"


def test_answer_is_stale_when_paper_index_version_changes(
    client, ready_paper, db_session
):
    created = _ask(client, ready_paper["paper_id"])

    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.index_version = f"{paper.index_version}-changed"
    db_session.commit()

    stored = client.get(f"/api/v1/answers/{created['answer_id']}")
    body = stored.json()
    assert body["verification_status"] == "failed"
    assert body["citations"] == []
    assert "answer_stale" in body["warnings"]


def test_answer_without_citations_is_downgraded(client, ready_paper, db_session):
    created = _ask(client, ready_paper["paper_id"])

    db_session.execute(
        delete(Citation).where(Citation.answer_id == uuid.UUID(created["answer_id"]))
    )
    db_session.commit()

    stored = client.get(f"/api/v1/answers/{created['answer_id']}")
    body = stored.json()
    assert body["verification_status"] == "failed"
    assert body["insufficient_evidence"] is True
    assert body["citations"] == []
    assert "citations_missing" in body["warnings"]


def test_citations_from_another_paper_are_dropped(
    client, ready_paper, bundle, db_session
):
    bundle.discovery.papers.append(sample_paper("2401.00002"))
    second = client.post("/api/v1/library/papers", json={"external_id": "2401.00002"})
    assert second.status_code == 202
    second_id = second.json()["paper_id"]
    assert wait_for_paper(client, second_id)["status"] == "ready"

    first_chunk = db_session.scalar(
        select(Chunk).where(Chunk.paper_id == uuid.UUID(ready_paper["paper_id"]))
    )
    assert first_chunk is not None

    def retrieve(question, paper_ids, limit, index_version):
        return [
            RetrievedChunk(
                chunk_id=first_chunk.id,
                paper_id=first_chunk.paper_id,
                text=first_chunk.text,
                score=0.9,
                section_path=first_chunk.section_path,
                page_start=first_chunk.page_start,
                page_end=first_chunk.page_end,
                char_start=first_chunk.char_start,
                char_end=first_chunk.char_end,
            )
        ]

    bundle.retriever.retrieve = retrieve
    created = _ask(client, second_id)
    assert created["verification_status"] == "insufficient"
    assert created["citations"] == []
    assert "no_valid_claims" in created["warnings"]

    citation_count = db_session.scalar(
        select(func.count())
        .select_from(Citation)
        .where(Citation.answer_id == uuid.UUID(created["answer_id"]))
    )
    assert citation_count == 0


def test_retrieved_chunk_ids_roundtrip_as_uuids(
    client, ready_paper, bundle, db_session
):
    created = _ask(client, ready_paper["paper_id"])
    db_session.expire_all()
    answer = db_session.get(Answer, uuid.UUID(created["answer_id"]))
    assert answer is not None
    assert answer.retrieved_chunk_ids == [bundle.retriever.chunk_id]
    assert all(
        isinstance(chunk_id, uuid.UUID) for chunk_id in answer.retrieved_chunk_ids
    )


def _validated(
    *, claims, citations, status="verified", insufficient=False
) -> ValidationResult:
    return ValidationResult(
        answer_text="The model used a dropout rate of 0.5.",
        verification_status=status,
        insufficient_evidence=insufficient,
        claims=claims,
        citations=citations,
    )


def test_claim_without_a_verified_citation_is_dropped(client, ready_paper, bundle):
    chunk_id = bundle.retriever.chunk_id
    bundle.validator.result = _validated(
        claims=[
            ClaimResult(
                text="The model used a dropout rate of 0.5.",
                chunk_id=chunk_id,
                verified=True,
            )
        ],
        citations=[],
    )

    created = _ask(client, ready_paper["paper_id"])
    assert created["verification_status"] == "insufficient"
    assert created["insufficient_evidence"] is True
    assert created["citations"] == []
    assert "missing_verified_citation" in created["warnings"]
    assert "no_valid_claims" in created["warnings"]


def test_claim_with_multiple_verified_citations_is_dropped(client, ready_paper, bundle):
    chunk_id = bundle.retriever.chunk_id
    bundle.validator.result = _validated(
        claims=[
            ClaimResult(
                text="The model used a dropout rate of 0.5.",
                chunk_id=chunk_id,
                verified=True,
            )
        ],
        citations=[
            ValidatedCitation(
                chunk_id=chunk_id,
                claim_index=0,
                quote="dropout rate of 0.5",
                support_status="verified",
            ),
            ValidatedCitation(
                chunk_id=chunk_id,
                claim_index=0,
                quote="The model used",
                support_status="verified",
            ),
        ],
    )

    created = _ask(client, ready_paper["paper_id"])
    assert created["verification_status"] == "insufficient"
    assert created["citations"] == []
    assert "multiple_verified_citations" in created["warnings"]


def test_citation_quote_not_in_retrieved_chunk_is_dropped(client, ready_paper, bundle):
    chunk_id = bundle.retriever.chunk_id
    bundle.validator.result = _validated(
        claims=[
            ClaimResult(
                text="The model used a dropout rate of 0.5.",
                chunk_id=chunk_id,
                verified=True,
            )
        ],
        citations=[
            ValidatedCitation(
                chunk_id=chunk_id,
                claim_index=0,
                quote="quote that does not exist",
                support_status="verified",
            )
        ],
    )

    created = _ask(client, ready_paper["paper_id"])
    assert created["verification_status"] == "insufficient"
    assert created["citations"] == []
    assert "invalid_citations_dropped" in created["warnings"]
    assert "no_valid_claims" in created["warnings"]


def test_inconsistent_insufficient_response_is_reset(client, ready_paper, bundle):
    chunk_id = bundle.retriever.chunk_id
    bundle.validator.result = _validated(
        claims=[
            ClaimResult(
                text="The model used a dropout rate of 0.5.",
                chunk_id=chunk_id,
                verified=True,
            )
        ],
        citations=[
            ValidatedCitation(
                chunk_id=chunk_id,
                claim_index=0,
                quote="dropout rate of 0.5",
                support_status="verified",
            )
        ],
        status="insufficient",
        insufficient=True,
    )

    created = _ask(client, ready_paper["paper_id"])
    assert created["verification_status"] == "insufficient"
    assert created["insufficient_evidence"] is True
    assert created["citations"] == []
    assert "inconsistent_insufficient_evidence" in created["warnings"]


def test_rejected_claims_do_not_mark_insufficient_as_inconsistent(
    client, ready_paper, bundle
):
    """Dropped (unverified) claims are diagnostics, not contradictory evidence."""

    bundle.validator.result = ValidationResult(
        answer_text=(
            "The paper does not contain enough evidence to answer this question."
        ),
        verification_status="insufficient",
        insufficient_evidence=True,
        claims=[
            ClaimResult(
                text="Unsupported claim.",
                chunk_id=bundle.retriever.chunk_id,
                verified=False,
                reason="quote_not_found",
            )
        ],
        citations=[],
        dropped_claim_count=1,
    )

    created = _ask(client, ready_paper["paper_id"])
    assert created["verification_status"] == "insufficient"
    assert created["insufficient_evidence"] is True
    assert created["citations"] == []
    assert "inconsistent_insufficient_evidence" not in created["warnings"]
