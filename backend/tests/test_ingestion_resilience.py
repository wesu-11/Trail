from __future__ import annotations

import multiprocessing
import threading
import time
import uuid

from fastapi.testclient import TestClient

from app.interfaces import AppServices, IngestionError
from app.main import create_app
from app.models import Paper
from app.providers import unavailable_rag_services
from app.services.library_service import (
    INGESTION_REGISTRY,
    _release_when_stopped,
)


def test_timeout_terminates_uncooperative_worker_and_allows_retry(
    client, bundle, settings, db_session
):
    settings.ingestion_deadline_seconds = 0.05
    bundle.ingestion.delay = 30
    bundle.ingestion.honor_cancel = False

    started = time.monotonic()
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    elapsed = time.monotonic() - started
    assert response.status_code == 504, response.text
    assert elapsed < 5
    error = response.json()["error"]
    assert error["code"] == "ingestion_timeout"
    paper_id = uuid.UUID(error["details"]["paper_id"])

    db_session.expire_all()
    stored = db_session.get(Paper, paper_id)
    assert stored.status == "failed"
    assert stored.error.startswith("ingestion_timeout:")
    assert not INGESTION_REGISTRY.is_active(paper_id)

    bundle.ingestion.delay = 0
    retried = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert retried.status_code == 200
    assert retried.json()["status"] == "ready"
    assert len(bundle.ingestion.calls) == 2


def test_registry_is_held_until_worker_process_exits():
    context = multiprocessing.get_context("fork")
    process = context.Process(target=time.sleep, args=(0.2,), daemon=True)
    process.start()
    finished = threading.Event()

    _release_when_stopped(process, finished.set)

    assert not finished.wait(0.05)
    assert finished.wait(2)


def test_unexpected_ingestion_error_returns_500(client, bundle, db_session):
    bundle.ingestion.error = RuntimeError("boom")
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"

    paper = db_session.query(Paper).one()
    assert paper.status == "failed"
    assert paper.error.startswith("internal_error:")


def test_pipeline_timeout_code_returns_504(client, bundle):
    bundle.ingestion.error = IngestionError(
        "embedding service timed out", code="embedding_timeout"
    )
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "embedding_timeout"


def test_missing_rag_services_returns_503_and_marks_failed(settings, bundle, db):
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
