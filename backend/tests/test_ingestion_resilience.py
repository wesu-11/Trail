from __future__ import annotations

import time
import uuid

from fastapi.testclient import TestClient

from app.interfaces import AppServices, IngestionError
from app.main import create_app
from app.models import Paper
from app.providers import unavailable_rag_services
from app.services.library_service import INGESTION_REGISTRY


def test_timeout_returns_504_and_blocks_retry_until_worker_finishes(
    client, bundle, settings, db_session
):
    settings.ingestion_deadline_seconds = 0.05
    bundle.ingestion.delay = 0.4
    bundle.ingestion.honor_cancel = False

    response = client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00001"}
    )
    assert response.status_code == 504, response.text
    error = response.json()["error"]
    assert error["code"] == "ingestion_timeout"
    paper_id = uuid.UUID(error["details"]["paper_id"])

    db_session.expire_all()
    stored = db_session.get(Paper, paper_id)
    assert stored.status == "failed"
    assert stored.error.startswith("ingestion_timeout:")

    retry = client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00001"}
    )
    assert retry.status_code == 409
    assert retry.json()["error"]["code"] == "paper_processing"
    assert retry.json()["error"]["details"]["reason"] == (
        "ingestion_worker_still_running"
    )

    assert bundle.ingestion.finished.wait(2)
    deadline = time.monotonic() + 2
    while INGESTION_REGISTRY.is_active(paper_id) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not INGESTION_REGISTRY.is_active(paper_id)

    bundle.ingestion.delay = 0
    retried = client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00001"}
    )
    assert retried.status_code == 200
    assert retried.json()["status"] == "ready"
    assert len(bundle.ingestion.calls) == 2


def test_unexpected_ingestion_error_returns_500(client, bundle, db_session):
    bundle.ingestion.error = RuntimeError("boom")
    response = client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00001"}
    )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"

    paper = db_session.query(Paper).one()
    assert paper.status == "failed"
    assert paper.error.startswith("internal_error:")


def test_pipeline_timeout_code_returns_504(client, bundle):
    bundle.ingestion.error = IngestionError(
        "embedding service timed out", code="embedding_timeout"
    )
    response = client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00001"}
    )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "embedding_timeout"


def test_missing_rag_services_returns_503_and_marks_failed(
    settings, bundle, db
):
    engine, factory = db
    application = create_app(
        settings=settings,
        services=AppServices(
            discovery=bundle.discovery,
            rag=unavailable_rag_services(),
        ),
        session_factory=factory,
    )
    with TestClient(application) as client:
        response = client.post(
            "/api/v1/library/papers", json={"external_id": "2401.00001"}
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"

    session = factory()
    try:
        paper = session.query(Paper).one()
        assert paper.status == "failed"
        assert paper.error.startswith("service_unavailable:")
    finally:
        session.close()
