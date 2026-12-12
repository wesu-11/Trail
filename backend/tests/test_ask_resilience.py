from __future__ import annotations

import uuid

from sqlalchemy import delete, func, select

from app.interfaces import RetrievedChunk
from app.models import Answer, Chunk, Citation, Paper
from tests.fakes import sample_paper

ASK = {"question": "What dropout rate was used?"}


def _ask(client, paper_id: str) -> dict:
    response = client.post(
        "/api/v1/ask", json={"paper_id": paper_id, **ASK}
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_answer_is_stale_after_reprocessing(
    client, ready_paper, bundle, db_session
):
    created = _ask(client, ready_paper["paper_id"])
    assert created["verification_status"] == "verified"

    paper_id = uuid.UUID(ready_paper["paper_id"])
    paper = db_session.get(Paper, paper_id)
    paper.status = "failed"
    db_session.commit()

    reprocessed = client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00001"}
    )
    assert reprocessed.status_code == 200
    assert reprocessed.json()["status"] == "ready"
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


def test_answer_without_citations_is_downgraded(
    client, ready_paper, db_session
):
    created = _ask(client, ready_paper["paper_id"])

    db_session.execute(
        delete(Citation).where(
            Citation.answer_id == uuid.UUID(created["answer_id"])
        )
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
    second = client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00002"}
    )
    assert second.status_code == 200
    second_id = second.json()["paper_id"]

    first_chunk = db_session.scalar(
        select(Chunk).where(
            Chunk.paper_id == uuid.UUID(ready_paper["paper_id"])
        )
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
    assert "no_verified_citations" in created["warnings"]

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
        isinstance(chunk_id, uuid.UUID)
        for chunk_id in answer.retrieved_chunk_ids
    )
