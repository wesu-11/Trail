"""PostgreSQL integration tests for forced paper reprocessing.

Skipped unless ``TRAIL_TEST_DATABASE_URL`` points at a disposable PostgreSQL
database (shared fixtures live in ``conftest.py``):

    TRAIL_TEST_DATABASE_URL=postgresql+psycopg://postgres@localhost/trail_test \
        python -m pytest tests/test_postgres_reprocessing.py

They run the real API against PostgreSQL and verify the transactional
replacement of the old document/chunks and the invalidation of stale answers.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.interfaces import IngestionError
from app.main import create_app
from app.models import IngestionJob, Paper

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; PostgreSQL reprocessing test skipped",
)


@pytest.fixture
def pg_client(settings, bundle, pg_factory):
    application = create_app(
        settings=settings,
        services=bundle.app_services(),
        session_factory=pg_factory,
    )
    with TestClient(application) as client:
        yield client


def _add(client) -> dict:
    from tests.conftest import wait_for_paper

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code in (200, 202), response.text
    body = response.json()
    if response.status_code == 200:
        return body
    detail = wait_for_paper(client, body["paper_id"])
    return {
        **detail,
        "document_id": (detail.get("document") or {}).get("document_id"),
    }


def _bind_retriever(factory, bundle, paper_id: str) -> None:
    """Point the fake retriever at a chunk that really exists in the database."""

    import uuid

    from sqlalchemy import select

    from app.models import Chunk

    session = factory()
    try:
        chunk = session.scalar(
            select(Chunk)
            .where(Chunk.paper_id == uuid.UUID(paper_id))
            .order_by(Chunk.chunk_index)
            .limit(1)
        )
    finally:
        session.close()
    assert chunk is not None
    bundle.retriever.chunk_id = chunk.id
    bundle.retriever.text = chunk.text


def _ask(client, paper_id: str) -> dict:
    response = client.post(
        "/api/v1/ask",
        json={"paper_id": paper_id, "question": "What dropout rate was used?"},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _force(client, external_id: str = "2401.00001"):
    return client.post(
        "/api/v1/library/papers",
        json={"external_id": external_id, "force": True},
    )


def test_force_replaces_chunks_transactionally_and_stales_answers(
    pg_client, bundle, pg_factory
):
    added = _add(pg_client)
    _bind_retriever(pg_factory, bundle, added["paper_id"])
    answer = _ask(pg_client, added["paper_id"])

    from tests.conftest import wait_for_paper

    bundle.ingestion.parser_version = "2.0"
    response = _force(pg_client)
    assert response.status_code == 202, response.text
    forced = wait_for_paper(pg_client, response.json()["paper_id"])
    assert forced["status"] == "ready"
    assert forced["paper_id"] == added["paper_id"]
    assert forced["document"]["document_id"] != added["document_id"]
    forced = {**forced, "document_id": forced["document"]["document_id"]}

    detail = pg_client.get(f"/api/v1/library/papers/{added['paper_id']}").json()
    assert detail["status"] == "ready"
    assert detail["document"]["document_id"] == forced["document_id"]
    assert detail["document"]["parser_version"] == "2.0"
    assert detail["chunk_count"] == forced["chunk_count"]

    stale = pg_client.get(f"/api/v1/answers/{answer['answer_id']}").json()
    assert stale["verification_status"] == "failed"
    assert stale["insufficient_evidence"] is True
    assert stale["citations"] == []
    assert "answer_stale" in stale["warnings"]


def test_forced_failure_preserves_the_previous_index(pg_client, bundle, pg_factory):
    added = _add(pg_client)
    _bind_retriever(pg_factory, bundle, added["paper_id"])
    answer = _ask(pg_client, added["paper_id"])

    from tests.conftest import wait_for_paper

    bundle.ingestion.error = IngestionError("boom", code="extraction_failed")
    response = _force(pg_client)
    assert response.status_code == 202, response.text
    settled = wait_for_paper(pg_client, response.json()["paper_id"])
    assert settled["status"] == "failed"
    assert settled["paper_id"] == added["paper_id"]

    detail = pg_client.get(f"/api/v1/library/papers/{added['paper_id']}").json()
    assert detail["document"]["document_id"] == added["document_id"]
    assert detail["chunk_count"] == added["chunk_count"]

    stored = pg_client.get(f"/api/v1/answers/{answer['answer_id']}").json()
    assert stored["verification_status"] == "verified"
    assert stored["citations"]


def test_force_keeps_a_single_paper_row(pg_client, pg_factory):
    from sqlalchemy import func, select

    from app.models import Document, Paper

    _add(pg_client)
    _force(pg_client)

    session = pg_factory()
    try:
        assert session.scalar(select(func.count()).select_from(Paper)) == 1
        assert session.scalar(select(func.count()).select_from(Document)) == 1
    finally:
        session.close()


def test_postgres_session_isolation_and_paper_job_cascade(pg_client, pg_factory):
    """A different cookie cannot read a job; owner deletion cascades history."""
    from sqlalchemy import func, select

    from tests.conftest import wait_for_paper

    response = pg_client.post(
        "/api/v1/library/papers", json={"external_id": "2401.00001"}
    )
    assert response.status_code == 202, response.text
    paper_id = response.json()["paper_id"]
    job_id = response.json()["job_id"]
    assert wait_for_paper(pg_client, paper_id)["status"] == "ready"

    with TestClient(pg_client.app) as other_session:
        assert (
            other_session.get(f"/api/v1/library/papers/{paper_id}").status_code == 404
        )
        assert other_session.get(f"/api/v1/library/jobs/{job_id}").status_code == 404
        assert (
            other_session.post(f"/api/v1/library/papers/{paper_id}/retry").status_code
            == 404
        )

    deleted = pg_client.delete(f"/api/v1/library/papers/{paper_id}")
    assert deleted.status_code == 204, deleted.text
    session = pg_factory()
    try:
        assert (
            session.scalar(select(func.count(Paper.id)).where(Paper.id == paper_id))
            == 0
        )
        assert (
            session.scalar(
                select(func.count(IngestionJob.id)).where(IngestionJob.id == job_id)
            )
            == 0
        )
    finally:
        session.close()


def test_postgres_retry_exhaustion_and_manual_retry(pg_client, bundle):
    """Transient attempts exhaust on PostgreSQL; manual retry creates fresh work."""
    from tests.conftest import wait_for_paper

    bundle.ingestion.error = IngestionError(
        "temporary extraction failure", code="extraction_failed", retryable=True
    )
    added = pg_client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert added.status_code == 202, added.text
    paper_id = added.json()["paper_id"]
    first_job_id = added.json()["job_id"]
    failed = wait_for_paper(pg_client, paper_id)
    assert failed["status"] == "failed"

    first_job = pg_client.get(f"/api/v1/library/papers/{paper_id}/job").json()
    assert first_job["job_id"] == first_job_id
    assert first_job["status"] == "failed"
    assert first_job["attempts"] == first_job["max_attempts"] == 3
    assert first_job["last_error_code"] == "extraction_failed"

    bundle.ingestion.error = None
    retried = pg_client.post(f"/api/v1/library/papers/{paper_id}/retry")
    assert retried.status_code == 202, retried.text
    assert retried.json()["job_id"] != first_job_id
    assert wait_for_paper(pg_client, paper_id)["status"] == "ready"
    latest = pg_client.get(f"/api/v1/library/papers/{paper_id}/job").json()
    assert latest["job_id"] == retried.json()["job_id"]
    assert latest["status"] == "succeeded"
    assert latest["attempts"] == 1
