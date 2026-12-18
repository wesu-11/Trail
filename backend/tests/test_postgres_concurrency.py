"""PostgreSQL regression tests for row-lock concurrency in the library service.

Skipped unless ``TRAIL_TEST_DATABASE_URL`` points at a disposable PostgreSQL
database (the ``vector`` extension is created if possible):

    TRAIL_TEST_DATABASE_URL=postgresql+psycopg://postgres@localhost/trail_test \
        python -m pytest tests/test_postgres_concurrency.py

SQLite cannot represent these semantics: it ignores ``FOR UPDATE`` and shares
no row locks between connections, so the post-lock state refresh can only be
verified against real PostgreSQL with two independent sessions.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.models import Paper
from app.services.library_service import LibraryService

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; PostgreSQL concurrency test skipped",
)


def _failed_paper(session, settings) -> Paper:
    paper = Paper(
        id=uuid.uuid4(),
        source="arxiv",
        external_id="2401.00001",
        title="Example Paper",
        authors=[],
        pdf_url="https://arxiv.org/pdf/2401.00001",
        status="failed",
        index_version=settings.index_version,
    )
    session.add(paper)
    session.commit()
    return paper


def test_postgres_locked_refresh_sees_concurrent_completion(
    pg_factory, bundle, settings
):
    """A concurrently completed ingestion is reused, not overwritten."""

    session_a = pg_factory()
    paper = _failed_paper(session_a, settings)
    # Load the row into session A's identity map before the other session acts.
    assert session_a.get(Paper, paper.id).status == "failed"
    session_a.commit()

    session_b = pg_factory()
    completed = session_b.get(Paper, paper.id)
    completed.status = "ready"
    session_b.commit()
    session_b.close()

    response = LibraryService(session_a, bundle.app_services(), settings).add_paper(
        "2401.00001"
    )

    assert response.reused is True
    assert response.status == "ready"
    assert len(bundle.ingestion.calls) == 0
    session_a.expire_all()
    assert session_a.get(Paper, paper.id).status == "ready"
    session_a.close()


def test_postgres_locked_refresh_sees_concurrent_job(pg_factory, bundle, settings):
    """A paper with an active job claimed concurrently is not ingested twice.

    The submission is idempotent: session A gets session B's job back
    instead of starting a second ingestion.
    """

    from app.models import IngestionJob

    session_a = pg_factory()
    paper = _failed_paper(session_a, settings)
    assert session_a.get(Paper, paper.id).status == "failed"
    session_a.commit()

    session_b = pg_factory()
    claimed = session_b.get(Paper, paper.id)
    claimed.status = "processing"
    claimed.processing_started_at = datetime.now(UTC)
    job_b = IngestionJob(
        paper_id=paper.id,
        session_id=None,
        kind="ingest",
        status="running",
        target_index_version=settings.index_version,
        attempts=1,
        max_attempts=3,
        lease_token=1,
        claimed_by="session-b",
        lease_expires_at=datetime.now(UTC) + timedelta(minutes=5),
    )
    session_b.add(job_b)
    session_b.commit()
    job_b_id = job_b.id
    session_b.close()

    response = LibraryService(session_a, bundle.app_services(), settings).add_paper(
        "2401.00001"
    )
    assert response.job_id == job_b_id
    assert response.status == "processing"
    assert len(bundle.ingestion.calls) == 0
    session_a.close()
