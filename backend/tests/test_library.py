from __future__ import annotations

import uuid
from datetime import UTC, datetime

from app.interfaces import IngestionError
from app.models import Paper


def test_add_paper_processes_and_persists(client, bundle, db_session):
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ready"
    assert body["chunk_count"] == 2
    assert body["references_count"] == 2
    assert body["document_id"] is not None
    assert body["processing_time_ms"] == 250
    assert body["error"] is None
    assert len(bundle.ingestion.calls) == 1

    paper_id = uuid.UUID(body["paper_id"])
    stored = db_session.get(Paper, paper_id)
    assert stored is not None
    assert stored.status == "ready"
    assert stored.index_version == "minilm-l6-v2__dim384__chunk-v1"


def test_add_existing_ready_paper_is_reused(client, ready_paper, bundle, db_session):
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["reused"] is True
    assert body["chunk_count"] == 2
    assert len(bundle.ingestion.calls) == 1


def test_add_unknown_paper_returns_404(client):
    response = client.post("/api/v1/library/papers", json={"external_id": "9999.99999"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "paper_not_found"


def test_add_while_processing_returns_conflict(client, ready_paper, bundle, db_session):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "processing"
    paper.processing_started_at = datetime.now(UTC)
    db_session.commit()

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 409
    body = response.json()
    assert body["error"]["code"] == "paper_processing"
    assert body["error"]["details"]["paper_id"] == ready_paper["paper_id"]
    assert len(bundle.ingestion.calls) == 1


def test_failed_ingestion_returns_failed_and_can_retry(client, bundle, db_session):
    bundle.ingestion.error = IngestionError("boom", code="extraction_failed")
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["error"] == "extraction_failed: boom"
    assert body["chunk_count"] == 0

    paper_id = uuid.UUID(body["paper_id"])
    stored = db_session.get(Paper, paper_id)
    assert stored is not None
    assert stored.status == "failed"

    bundle.ingestion.error = None
    retry = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert retry.status_code == 200
    retry_body = retry.json()
    assert retry_body["status"] == "ready"
    assert retry_body["chunk_count"] == 2
    assert retry_body["paper_id"] == body["paper_id"]
    assert len(bundle.ingestion.calls) == 2


def test_empty_extraction_marks_paper_failed(client, bundle):
    bundle.ingestion.chunk_count = 0
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "failed"
    assert body["chunk_count"] == 0
    assert body["error"].startswith("no_extractable_text")


def test_list_and_get_paper(client, ready_paper):
    listing = client.get("/api/v1/library/papers")
    assert listing.status_code == 200
    items = listing.json()["items"]
    assert len(items) == 1
    assert items[0]["paper_id"] == ready_paper["paper_id"]
    assert items[0]["chunk_count"] == 2
    assert items[0]["references_count"] == 2

    detail = client.get(f"/api/v1/library/papers/{ready_paper['paper_id']}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["title"] == "Example Paper"
    assert body["status"] == "ready"
    assert body["document"]["page_count"] == 8
    assert body["references"] == ["Reference one", "Reference two"]


def test_get_missing_paper_returns_404(client):
    missing = uuid.uuid4()
    response = client.get(f"/api/v1/library/papers/{missing}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "paper_not_found"
