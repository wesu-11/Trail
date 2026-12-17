"""PostgreSQL integration test for deleting a paper during Ask generation.

Skipped unless ``TRAIL_TEST_DATABASE_URL`` points at a disposable PostgreSQL
database (shared fixtures live in ``conftest.py``).  SQLite does not enforce
the paper foreign key on ``queries``/``answers`` by default, so the mid-flight
deletion race can only be verified faithfully against PostgreSQL:

    TRAIL_TEST_DATABASE_URL=postgresql+psycopg://postgres@localhost/trail_test \
        python -m pytest tests/test_postgres_ask_delete.py
"""

from __future__ import annotations

import os
import threading
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.main import create_app
from app.models import Answer, Chunk, Citation, Paper, Query

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; PostgreSQL Ask/delete test skipped",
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


def _add_ready_paper(client, pg_factory, bundle) -> str:
    from tests.conftest import wait_for_paper

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code in (200, 202), response.text
    paper_id = response.json()["paper_id"]
    detail = wait_for_paper(client, paper_id)
    assert detail["status"] == "ready", detail

    session = pg_factory()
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
    return paper_id


def test_postgres_delete_during_generation_returns_409_without_orphans(
    pg_client, bundle, pg_factory, settings
):
    paper_id = _add_ready_paper(pg_client, pg_factory, bundle)
    token = pg_client.cookies.get(settings.session_cookie_name)
    assert token

    started = threading.Event()
    release = threading.Event()
    original_generate = bundle.generator.generate_structured

    def blocking_generate(*args, **kwargs):
        started.set()
        if not release.wait(timeout=15):
            raise AssertionError("test did not release generation")
        return original_generate(*args, **kwargs)

    bundle.generator.generate_structured = blocking_generate
    outcome: dict[str, object] = {}

    def ask() -> None:
        try:
            outcome["response"] = pg_client.post(
                "/api/v1/ask",
                json={"paper_id": paper_id, "question": "What dropout rate?"},
            )
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            outcome["error"] = exc

    thread = threading.Thread(target=ask)
    thread.start()
    try:
        assert started.wait(timeout=15), "Ask never reached generation"
        deleter = TestClient(pg_client.app)
        deleter.cookies.set(settings.session_cookie_name, token)
        try:
            deleted = deleter.delete(f"/api/v1/library/papers/{paper_id}")
        finally:
            deleter.close()
        assert deleted.status_code == 204, deleted.text
    finally:
        release.set()
        thread.join(timeout=20)

    assert not thread.is_alive()
    assert "error" not in outcome, outcome.get("error")
    response = outcome["response"]
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "paper_deleted"

    session = pg_factory()
    try:
        assert (
            session.scalar(
                select(func.count(Paper.id)).where(Paper.id == uuid.UUID(paper_id))
            )
            == 0
        )
        assert (
            session.scalar(
                select(func.count(Query.id)).where(
                    Query.paper_id == uuid.UUID(paper_id)
                )
            )
            == 0
        )
        assert session.scalar(select(func.count(Answer.id))) == 0
        assert session.scalar(select(func.count(Citation.id))) == 0
    finally:
        session.close()
