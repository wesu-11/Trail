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
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 200, response.text
    return response.json()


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

    bundle.ingestion.parser_version = "2.0"
    response = _force(pg_client)
    assert response.status_code == 200, response.text
    forced = response.json()
    assert forced["status"] == "ready"
    assert forced["paper_id"] == added["paper_id"]
    assert forced["document_id"] != added["document_id"]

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

    bundle.ingestion.error = IngestionError("boom", code="extraction_failed")
    response = _force(pg_client)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "failed"
    assert response.json()["paper_id"] == added["paper_id"]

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
