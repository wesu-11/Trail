"""PostgreSQL-only queue semantics: SKIP LOCKED claiming and fencing.

Gated on ``TRAIL_TEST_DATABASE_URL`` (see ``conftest.py`` fixtures):

    TRAIL_TEST_DATABASE_URL=postgresql+psycopg://postgres@localhost/trail_test \
        python -m pytest tests/test_ingestion_jobs_postgres.py

SQLite ignores ``FOR UPDATE SKIP LOCKED``; these tests verify the real
PostgreSQL behavior with independent sessions/connections.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select

from app.interfaces import IngestionRequest
from app.models import Chunk, Document, IngestionJob, Paper
from app.services.ingestion_worker import (
    IngestionWorker,
    claim_next_job,
    reap_expired_jobs,
)

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; PostgreSQL ingestion job tests skipped",
)


def _seed_job(factory, settings) -> tuple[uuid.UUID, uuid.UUID]:
    session = factory()
    try:
        paper = Paper(
            id=uuid.uuid4(),
            source="arxiv",
            external_id=f"2401.{uuid.uuid4().int % 100000:05d}",
            title="Seeded Paper",
            authors=[],
            pdf_url="https://arxiv.org/pdf/2401.00001",
            status="queued",
            index_version=settings.index_version,
        )
        session.add(paper)
        session.flush()
        job = IngestionJob(
            paper_id=paper.id,
            kind="ingest",
            status="queued",
            target_index_version=settings.index_version,
            attempts=0,
            max_attempts=3,
            lease_token=0,
        )
        session.add(job)
        session.commit()
        return paper.id, job.id
    finally:
        session.close()


def test_postgres_concurrent_claims_award_each_job_once(pg_factory, settings):
    seeded = {_seed_job(pg_factory, settings)[1] for _ in range(6)}
    claimed: list[uuid.UUID] = []
    lock = threading.Lock()
    barrier = threading.Barrier(12)
    errors: list[BaseException] = []

    def claim() -> None:
        try:
            barrier.wait(timeout=10)
            job = claim_next_job(pg_factory, "pg-worker", lease_seconds=60)
            if job is not None:
                with lock:
                    claimed.append(job.job_id)
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=claim) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)

    assert errors == []
    assert len(claimed) == 6
    assert set(claimed) == seeded


def test_postgres_single_job_claimed_exactly_once(pg_factory, settings):
    _paper_id, job_id = _seed_job(pg_factory, settings)
    claimed: list[uuid.UUID] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def claim() -> None:
        try:
            barrier.wait(timeout=10)
            job = claim_next_job(pg_factory, "pg-worker", lease_seconds=60)
            if job is not None:
                with lock:
                    claimed.append(job.job_id)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=claim) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)

    assert errors == []
    assert claimed == [job_id]


def test_postgres_stale_attempt_fenced_out(pg_factory, bundle, settings):
    _paper_id, job_id = _seed_job(pg_factory, settings)
    services = bundle.app_services()
    worker = IngestionWorker(pg_factory, services, settings)

    claim_a = claim_next_job(pg_factory, "worker-a", lease_seconds=60)
    assert claim_a is not None and claim_a.lease_token == 1

    session = pg_factory()
    try:
        job = session.get(IngestionJob, job_id)
        job.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        session.commit()
    finally:
        session.close()
    assert reap_expired_jobs(pg_factory) == 1

    claim_b = claim_next_job(pg_factory, "worker-b", lease_seconds=60)
    assert claim_b is not None and claim_b.lease_token == 2

    def request_for(claimed):
        from app.interfaces import IngestionRequest

        session = pg_factory()
        try:
            paper = session.get(Paper, claimed.paper_id)
            return IngestionRequest(
                paper_id=paper.id,
                document_id=uuid.uuid4(),
                external_id=paper.external_id,
                pdf_url=paper.pdf_url or "",
                title=paper.title,
                authors=list(paper.authors or []),
                data_dir="unused",
                deadline_seconds=60.0,
            )
        finally:
            session.close()

    result_b = bundle.ingestion.process(request_for(claim_b))
    worker._persist_claimed(
        claim_b, request_for(claim_b), result_b, time.perf_counter()
    )

    result_a = bundle.ingestion.process(request_for(claim_a))
    result_a.chunks = result_a.chunks[:1]
    worker._persist_claimed(
        claim_a, request_for(claim_a), result_a, time.perf_counter()
    )

    session = pg_factory()
    try:
        job = session.get(IngestionJob, job_id)
        assert job.status == "succeeded"
        assert session.get(Paper, claim_b.paper_id).status == "ready"
        count = session.scalar(
            select(func.count(Chunk.id)).where(Chunk.paper_id == claim_b.paper_id)
        )
        assert count == 2
    finally:
        session.close()


def test_postgres_success_write_rolls_back_with_document_persistence_failure(
    pg_factory, bundle, settings, monkeypatch
):
    """The job success transition cannot commit without the paper index."""
    paper_id, job_id = _seed_job(pg_factory, settings)
    claimed = claim_next_job(pg_factory, "atomic-worker", lease_seconds=60)
    assert claimed is not None

    session = pg_factory()
    try:
        paper = session.get(Paper, paper_id)
        request = IngestionRequest(
            paper_id=paper.id,
            document_id=uuid.uuid4(),
            external_id=paper.external_id,
            pdf_url=paper.pdf_url or "",
            title=paper.title,
            authors=list(paper.authors or []),
            data_dir="unused",
            deadline_seconds=60.0,
        )
    finally:
        session.close()
    result = bundle.ingestion.process(request)

    from app.services.library_service import LibraryService

    def fail_persist(*args, **kwargs):
        raise RuntimeError("injected document persistence failure")

    monkeypatch.setattr(LibraryService, "_persist_result", fail_persist)
    worker = IngestionWorker(pg_factory, bundle.app_services(), settings)
    worker._persist_claimed(claimed, request, result, time.perf_counter())

    session = pg_factory()
    try:
        job = session.get(IngestionJob, job_id)
        paper = session.get(Paper, paper_id)
        assert job.status == "queued"
        assert job.finished_at is None
        assert job.lease_expires_at is None
        assert paper.status == "queued"
        assert (
            session.scalar(
                select(func.count(Document.id)).where(Document.paper_id == paper_id)
            )
            == 0
        )
        assert (
            session.scalar(
                select(func.count(Chunk.id)).where(Chunk.paper_id == paper_id)
            )
            == 0
        )
    finally:
        session.close()
