from __future__ import annotations

import uuid

from app.interfaces import (
    ClaimResult,
    GenerationError,
    ValidatedCitation,
    ValidationResult,
)


def test_ask_returns_verified_answer_and_persists(client, ready_paper, bundle):
    response = client.post(
        "/api/v1/ask",
        json={
            "paper_id": ready_paper["paper_id"],
            "question": "What dropout rate was used?",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verification_status"] == "verified"
    assert body["insufficient_evidence"] is False
    assert body["paper_id"] == ready_paper["paper_id"]
    assert body["title"] == "Example Paper"
    # Provenance describes the actual generator component (the fake here),
    # not the configured provider name -- see QAService._generator_identity.
    assert body["provider"] == "fake"
    assert body["model"] == "fake-model"
    assert body["embedding_model"] == "all-MiniLM-L6-v2"
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    assert citation["chunk_id"] == str(bundle.retriever.chunk_id)
    assert citation["quote"] == "dropout rate of 0.5"
    assert citation["support_status"] == "verified"
    assert citation["page_start"] == 4

    stored = client.get(f"/api/v1/answers/{body['answer_id']}")
    assert stored.status_code == 200
    stored_body = stored.json()
    assert stored_body["answer"] == body["answer"]
    assert len(stored_body["citations"]) == 1
    assert stored_body["citations"][0]["chunk_id"] == str(bundle.retriever.chunk_id)


def test_ask_insufficient_when_no_candidates(client, ready_paper, bundle):
    bundle.retriever.empty = True
    response = client.post(
        "/api/v1/ask",
        json={"paper_id": ready_paper["paper_id"], "question": "Unknown?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["verification_status"] == "insufficient"
    assert body["insufficient_evidence"] is True
    assert body["citations"] == []
    assert body["answer"]

    stored = client.get(f"/api/v1/answers/{body['answer_id']}")
    assert stored.status_code == 200
    assert stored.json()["verification_status"] == "insufficient"


def test_ask_filters_unsupported_citations(client, ready_paper, bundle):
    bundle.validator.result = ValidationResult(
        answer_text="Partial answer.",
        verification_status="partial",
        insufficient_evidence=False,
        claims=[
            ClaimResult(
                text="Supported.",
                chunk_id=bundle.retriever.chunk_id,
                verified=True,
            ),
            ClaimResult(
                text="Not supported.",
                chunk_id=bundle.retriever.chunk_id,
                verified=False,
                reason="quote_not_found",
            ),
        ],
        citations=[
            ValidatedCitation(
                chunk_id=bundle.retriever.chunk_id,
                claim_index=0,
                quote="dropout rate of 0.5",
                support_status="verified",
            ),
            ValidatedCitation(
                chunk_id=bundle.retriever.chunk_id,
                claim_index=1,
                quote="not in the chunk",
                support_status="unsupported",
            ),
        ],
        dropped_claim_count=1,
    )
    response = client.post(
        "/api/v1/ask",
        json={"paper_id": ready_paper["paper_id"], "question": "Anything?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["verification_status"] == "partial"
    assert len(body["citations"]) == 1
    assert body["citations"][0]["support_status"] == "verified"


def test_ask_generator_failure_returns_502(client, ready_paper, bundle):
    bundle.generator.error = GenerationError("provider down", code="provider_error")
    response = client.post(
        "/api/v1/ask",
        json={"paper_id": ready_paper["paper_id"], "question": "Anything?"},
    )
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_error"


def test_ask_missing_paper_returns_404(client):
    response = client.post(
        "/api/v1/ask",
        json={"paper_id": str(uuid.uuid4()), "question": "Anything?"},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "paper_not_found"


def test_get_missing_answer_returns_404(client):
    response = client.get(f"/api/v1/answers/{uuid.uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "answer_not_found"


def test_ask_incompatible_embeddings_returns_422(client, ready_paper, bundle):
    from app.interfaces import RetrievalError

    bundle.retriever.error = RetrievalError(
        "The stored index was built with a different embedding configuration.",
        code="index_incompatible",
        details={"incompatible_chunks": 2},
    )
    response = client.post(
        "/api/v1/ask",
        json={"paper_id": ready_paper["paper_id"], "question": "What dropout?"},
    )
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "index_incompatible"
