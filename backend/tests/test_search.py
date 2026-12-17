from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from app.interfaces import RetrievalError
from app.models import Paper, ResearchSession
from app.services.search_service import release_paper_snapshot


def test_search_returns_passages(client, ready_paper, bundle):
    response = client.post(
        "/api/v1/search",
        json={
            "paper_id": ready_paper["paper_id"],
            "query": "What dropout rate was used?",
            "limit": 5,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["query"] == "What dropout rate was used?"
    assert len(body["results"]) == 1
    result = body["results"]
    assert result[0]["chunk_id"] == str(bundle.retriever.chunk_id)
    assert result[0]["paper_id"] == ready_paper["paper_id"]
    assert result[0]["title"] == "Example Paper"
    assert result[0]["score"] == 0.82
    assert result[0]["section_path"] == "3 Method"


def test_search_rejects_blank_query(client, ready_paper):
    response = client.post(
        "/api/v1/search",
        json={"paper_id": ready_paper["paper_id"], "query": "   "},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_search_missing_paper_returns_404(client):
    response = client.post(
        "/api/v1/search",
        json={"paper_id": str(uuid.uuid4()), "query": "anything"},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "paper_not_found"


def test_search_paper_not_ready_returns_422(client, ready_paper, db_session):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "failed"
    db_session.commit()
    response = client.post(
        "/api/v1/search",
        json={"paper_id": ready_paper["paper_id"], "query": "anything"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "paper_not_ready"


def test_search_index_version_mismatch_returns_422(client, ready_paper, db_session):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.index_version = "old-index"
    db_session.commit()
    response = client.post(
        "/api/v1/search",
        json={"paper_id": ready_paper["paper_id"], "query": "anything"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "index_version_mismatch"


def test_search_retriever_failure_returns_502(client, ready_paper, bundle):
    bundle.retriever.error = RetrievalError("index offline", code="retrieval_failed")
    response = client.post(
        "/api/v1/search",
        json={"paper_id": ready_paper["paper_id"], "query": "anything"},
    )
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "retrieval_failed"


def test_search_embedding_too_long_returns_422(client, ready_paper, bundle):
    bundle.retriever.error = RetrievalError(
        "An embedding input exceeds the model's maximum length.",
        code="embedding_input_too_long",
    )
    response = client.post(
        "/api/v1/search",
        json={"paper_id": ready_paper["paper_id"], "query": "too long"},
    )
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "embedding_input_too_long"


def test_search_rate_limited_returns_429(client, ready_paper, bundle):
    bundle.retriever.error = RetrievalError("slow down", code="rate_limited")
    response = client.post(
        "/api/v1/search",
        json={"paper_id": ready_paper["paper_id"], "query": "anything"},
    )
    assert response.status_code == 429, response.text
    assert response.json()["error"]["code"] == "rate_limited"


def test_search_releases_db_connection_during_retrieval(
    client, ready_paper, bundle, db_session
):
    from app.services.ingestion_worker import stop_all_workers

    db_session.rollback()
    stop_all_workers(grace_seconds=1.0)
    engine = client.app.state.engine
    assert engine.pool.checkedout() == 0
    checked_out_during_retrieval: list[int] = []
    original = bundle.retriever.retrieve

    def retrieve(*args, **kwargs):
        checked_out_during_retrieval.append(engine.pool.checkedout())
        return original(*args, **kwargs)

    bundle.retriever.retrieve = retrieve
    response = client.post(
        "/api/v1/search",
        json={"paper_id": ready_paper["paper_id"], "query": "dropout"},
    )
    assert response.status_code == 200, response.text
    assert checked_out_during_retrieval == [0]
    assert engine.pool.checkedout() == 0


def test_search_incompatible_embeddings_returns_422(client, ready_paper, bundle):
    bundle.retriever.error = RetrievalError(
        "The stored index was built with a different embedding configuration.",
        code="index_incompatible",
        details={"incompatible_chunks": 2},
    )
    response = client.post(
        "/api/v1/search",
        json={"paper_id": ready_paper["paper_id"], "query": "dropout", "limit": 5},
    )
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "index_incompatible"
    assert error["details"]["incompatible_chunks"] == 2


# -- paper snapshot release -----------------------------------------------------


def _new_session_row() -> ResearchSession:
    now = datetime.now(UTC)
    return ResearchSession(
        token_hash=uuid.uuid4().hex * 2,
        created_at=now,
        last_seen_at=now,
    )


def test_release_paper_snapshot_releases_transaction_and_keeps_fields(
    client, ready_paper, db_session
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    expected = (
        paper.id,
        paper.title,
        paper.status,
        paper.index_version,
        paper.session_id,
    )

    release_paper_snapshot(db_session, paper)

    assert paper not in db_session
    assert not db_session.in_transaction()
    # Detached column values remain available after the read transaction
    # ends (a rollback on an attached instance would expire them).
    assert (
        paper.id,
        paper.title,
        paper.status,
        paper.index_version,
        paper.session_id,
    ) == expected


def test_release_paper_snapshot_preserves_pending_new_row(
    client, ready_paper, db_session
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    pending = _new_session_row()
    db_session.add(pending)

    release_paper_snapshot(db_session, paper)

    assert paper not in db_session
    assert paper.title == "Example Paper"
    assert pending in db_session.new
    assert db_session.in_transaction()
    db_session.rollback()


def test_release_paper_snapshot_preserves_pending_dirty_change(
    client, ready_paper, db_session
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    other = _new_session_row()
    db_session.add(other)
    db_session.commit()
    other = db_session.get(ResearchSession, other.id)
    touched = other.last_seen_at + timedelta(seconds=5)
    other.last_seen_at = touched

    release_paper_snapshot(db_session, paper)

    assert paper not in db_session
    assert other in db_session.dirty
    assert db_session.in_transaction()
    assert other.last_seen_at == touched
    db_session.rollback()


def test_release_paper_snapshot_preserves_pending_deletion(
    client, ready_paper, db_session
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    other = _new_session_row()
    db_session.add(other)
    db_session.commit()
    other = db_session.get(ResearchSession, other.id)
    db_session.delete(other)

    release_paper_snapshot(db_session, paper)

    assert paper not in db_session
    assert other in db_session.deleted
    assert db_session.in_transaction()
    db_session.rollback()
