from __future__ import annotations

import uuid

from app.interfaces import RetrievalError
from app.models import Paper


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
