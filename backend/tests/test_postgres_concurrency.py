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
from datetime import UTC, datetime

import pytest

from app.errors import PaperProcessingError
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


def test_postgres_locked_refresh_sees_concurrent_claim(pg_factory, bundle, settings):
    """A paper claimed by another session while we waited is not ingested twice."""

    session_a = pg_factory()
    paper = _failed_paper(session_a, settings)
    assert session_a.get(Paper, paper.id).status == "failed"
    session_a.commit()

    session_b = pg_factory()
    claimed = session_b.get(Paper, paper.id)
    claimed.status = "processing"
    claimed.processing_started_at = datetime.now(UTC)
    session_b.commit()
    session_b.close()

    with pytest.raises(PaperProcessingError):
        LibraryService(session_a, bundle.app_services(), settings).add_paper(
            "2401.00001"
        )
    assert len(bundle.ingestion.calls) == 0
    session_a.close()
