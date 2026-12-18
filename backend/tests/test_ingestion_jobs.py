"""Queue-level tests for the PostgreSQL-backed ingestion job system.

Covered here: prompt 202 enqueue, atomic claiming under concurrency,
duplicate-submission idempotency, session isolation for jobs, the retry
endpoint, retryable backoff, lease-expiry reaping, fencing of stale
attempts, delete/cascade behavior, and manual draining with the worker
disabled.  Real PostgreSQL claim semantics are covered separately in
``test_postgres_concurrency.py`` / ``test_ingestion_jobs_postgres.py``
(gated on ``TRAIL_TEST_DATABASE_URL``).
"""

from __future__ import annotations

import threading
import time
import uuid
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.interfaces import IngestionError
from app.models import IngestionJob, Paper
from app.services.ingestion_worker import (
    IngestionWorker,
    claim_next_job,
    reap_expired_jobs,
)
from app.services.library_service import LibraryService
from tests.conftest import wait_for_paper
from tests.fakes import sample_paper


def _seed_job(factory, settings, *, status="queued", attempts=0, session_id=None):
    session = factory()
    try:
        paper = Paper(
            id=uuid.uuid4(),
            session_id=session_id,
            source="arxiv",
            external_id=f"2401.{uuid.uuid4().int % 100000:05d}",
            title="Seeded Paper",
            authors=[],
            pdf_url="https://arxiv.org/pdf/2401.00001",
            status="queued" if status == "queued" else "processing",
            index_version=settings.index_version,
        )
        session.add(paper)
        session.flush()
        job = IngestionJob(
            paper_id=paper.id,
            session_id=session_id,
            kind="ingest",
            status=status,
            target_index_version=settings.index_version,
            attempts=attempts,
            max_attempts=3,
            lease_expires_at=(
                datetime.now(UTC) + timedelta(minutes=5)
                if status == "running"
                else None
            ),
            lease_token=1 if status == "running" else 0,
            claimed_by="seed" if status == "running" else None,
        )
        session.add(job)
        session.commit()
        return paper.id, job.id
    finally:
        session.close()


# -- enqueue / prompt response --------------------------------------------


def test_add_paper_returns_202_immediately_while_ingestion_runs(
    client, bundle, settings
):
    bundle.ingestion.delay = 2.0
    started_at = time.monotonic()
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    elapsed = time.monotonic() - started_at

    assert response.status_code == 202, response.text
    assert elapsed < 1.5  # well before the 2s ingestion finishes
    body = response.json()
    assert body["status"] in ("queued", "processing")
    assert body["job_id"] is not None
    assert wait_for_paper(client, body["paper_id"])["status"] == "ready"


def test_job_row_persisted_before_response(client, db_session):
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 202
    job_id = uuid.UUID(response.json()["job_id"])
    db_session.expire_all()
    job = db_session.get(IngestionJob, job_id)
    assert job is not None
    assert job.paper_id == uuid.UUID(response.json()["paper_id"])
    assert job.session_id is not None
    assert job.target_index_version
    assert wait_for_paper(client, str(job.paper_id))["status"] == "ready"


def test_duplicate_submission_returns_same_job(client, bundle):
    bundle.ingestion.delay = 1.0
    first = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert first.status_code == 202
    assert bundle.ingestion.started.wait(10) or first.json()["status"] == "processing"

    second = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert second.status_code == 202, second.text
    assert second.json()["job_id"] == first.json()["job_id"]
    assert second.json()["paper_id"] == first.json()["paper_id"]

    assert wait_for_paper(client, first.json()["paper_id"])["status"] == "ready"
    assert len(bundle.ingestion.calls) == 1


def test_force_while_job_active_returns_409(client, bundle):
    bundle.ingestion.delay = 1.5
    first = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert first.status_code == 202
    assert bundle.ingestion.started.wait(10)

    forced = client.post(
        "/api/v1/library/papers",
        json={"external_id": "2401.00001", "force": True},
    )
    assert forced.status_code == 409, forced.text
    assert forced.json()["error"]["code"] == "paper_processing"
    assert forced.json()["error"]["details"]["job_id"] == first.json()["job_id"]
    assert wait_for_paper(client, first.json()["paper_id"])["status"] == "ready"


# -- claiming ---------------------------------------------------------------


def test_concurrent_claims_award_each_job_once(db, settings):
    _, factory = db
    job_ids = {_seed_job(factory, settings)[1] for _ in range(6)}
    claimed: list[uuid.UUID] = []
    lock = threading.Lock()
    barrier = threading.Barrier(12)

    def claim() -> None:
        barrier.wait(timeout=10)
        job = claim_next_job(factory, "test-worker", lease_seconds=60)
        if job is not None:
            with lock:
                claimed.append(job.job_id)

    threads = [threading.Thread(target=claim) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert len(claimed) == 6
    assert set(claimed) == job_ids


def test_single_job_claimed_exactly_once_under_contention(db, settings):
    _, factory = db
    _paper_id, job_id = _seed_job(factory, settings)
    claimed: list[uuid.UUID] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def claim() -> None:
        barrier.wait(timeout=10)
        job = claim_next_job(factory, "test-worker", lease_seconds=60)
        if job is not None:
            with lock:
                claimed.append(job.job_id)

    threads = [threading.Thread(target=claim) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert claimed == [job_id]


def test_claim_skips_jobs_not_yet_due(db, settings):
    _, factory = db
    paper_id, job_id = _seed_job(factory, settings)
    session = factory()
    try:
        job = session.get(IngestionJob, job_id)
        job.run_after = datetime.now(UTC) + timedelta(hours=1)
        session.commit()
    finally:
        session.close()

    assert claim_next_job(factory, "w", lease_seconds=60) is None

    session = factory()
    try:
        job = session.get(IngestionJob, job_id)
        job.run_after = datetime.now(UTC) - timedelta(seconds=1)
        session.commit()
    finally:
        session.close()
    claimed = claim_next_job(factory, "w", lease_seconds=60)
    assert claimed is not None and claimed.paper_id == paper_id


# -- session isolation --------------------------------------------------------


def test_other_session_cannot_read_or_retry_job(app, client):
    added = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert added.status_code == 202
    paper_id = added.json()["paper_id"]
    job_id = added.json()["job_id"]
    assert wait_for_paper(client, paper_id)["status"] == "ready"

    other = TestClient(app)
    assert other.get(f"/api/v1/library/papers/{paper_id}/job").status_code == 404
    assert other.get(f"/api/v1/library/jobs/{job_id}").status_code == 404
    retry = other.post(f"/api/v1/library/papers/{paper_id}/retry")
    assert retry.status_code == 404
    assert other.get(f"/api/v1/library/papers/{paper_id}").status_code == 404


def test_unknown_job_returns_404(client):
    response = client.get(f"/api/v1/library/jobs/{uuid.uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "ingestion_job_not_found"


def test_job_status_endpoint_shows_lifecycle(client):
    added = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    job_id = added.json()["job_id"]
    settled = wait_for_paper(client, added.json()["paper_id"])
    assert settled["status"] == "ready"

    by_paper = client.get(f"/api/v1/library/papers/{added.json()['paper_id']}/job")
    assert by_paper.status_code == 200
    body = by_paper.json()
    assert body["job_id"] == job_id
    assert body["status"] == "succeeded"
    assert body["attempts"] == 1
    assert body["enqueued_at"] is not None
    assert body["started_at"] is not None
    assert body["finished_at"] is not None

    by_id = client.get(f"/api/v1/library/jobs/{job_id}")
    assert by_id.status_code == 200
    assert by_id.json()["job_id"] == job_id


# -- retry endpoint -----------------------------------------------------------


def test_retry_endpoint_requeues_failed_paper(client, bundle):
    bundle.ingestion.error = IngestionError("boom", code="extraction_failed")
    added = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert wait_for_paper(client, added.json()["paper_id"])["status"] == "failed"

    bundle.ingestion.error = None
    retry = client.post(f"/api/v1/library/papers/{added.json()['paper_id']}/retry")
    assert retry.status_code == 202, retry.text
    assert retry.json()["status"] == "queued"
    assert retry.json()["job_id"] != added.json()["job_id"]
    assert wait_for_paper(client, added.json()["paper_id"])["status"] == "ready"


def test_retry_ready_paper_returns_409(client, ready_paper):
    response = client.post(f"/api/v1/library/papers/{ready_paper['paper_id']}/retry")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "paper_already_ready"


def test_retry_unknown_paper_returns_404(client):
    response = client.post(f"/api/v1/library/papers/{uuid.uuid4()}/retry")
    assert response.status_code == 404


def test_retry_is_idempotent_while_active(client, bundle):
    bundle.ingestion.delay = 1.5
    added = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert bundle.ingestion.started.wait(10)
    retry = client.post(f"/api/v1/library/papers/{added.json()['paper_id']}/retry")
    assert retry.status_code == 202
    assert retry.json()["job_id"] == added.json()["job_id"]
    assert wait_for_paper(client, added.json()["paper_id"])["status"] == "ready"
    assert len(bundle.ingestion.calls) == 1


# -- retries, backoff, lease reaping ------------------------------------------


def test_retryable_failure_backs_off(db, bundle, settings):
    _engine, factory = db
    settings.ingestion_retry_backoff_seconds = 30.0
    settings.ingestion_retry_max_backoff_seconds = 600.0
    # Drive the worker manually; add_paper must not dispatch a thread.
    settings.ingestion_worker_enabled = False
    worker = IngestionWorker(factory, bundle.app_services(), settings)
    bundle.ingestion.error = IngestionError(
        "later", code="pdf_download_failed", retryable=True
    )

    session = factory()
    service = LibraryService(session, bundle.app_services(), settings)
    response = service.add_paper("2401.00001")
    session.close()
    assert response.status == "queued"

    # Worker disabled dispatch is not in play for run_once: drive manually.
    assert worker.run_once() is True
    # Backoff: the job is queued again but not due, so nothing claims it.
    assert worker.run_once() is False

    session = factory()
    try:
        job = session.get(IngestionJob, response.job_id)
        assert job.status == "queued"
        assert job.attempts == 1
        assert job.last_error_code == "pdf_download_failed"
        run_after = job.run_after
        if run_after.tzinfo is None:
            run_after = run_after.replace(tzinfo=UTC)
        assert (run_after - datetime.now(UTC)).total_seconds() > 10
        paper = session.get(Paper, response.paper_id)
        assert paper.status == "queued"
    finally:
        session.close()


def test_expired_lease_requeued_then_failed_at_max_attempts(db, settings):
    _, factory = db
    paper_id, job_id = _seed_job(factory, settings, status="running", attempts=1)

    session = factory()
    try:
        job = session.get(IngestionJob, job_id)
        job.lease_expires_at = datetime.now(UTC) - timedelta(seconds=5)
        session.commit()
    finally:
        session.close()

    assert reap_expired_jobs(factory) == 1
    session = factory()
    try:
        job = session.get(IngestionJob, job_id)
        assert job.status == "queued"
        assert job.lease_expires_at is None
        assert job.last_error_code == "lease_expired"
        assert session.get(Paper, paper_id).status == "queued"

        # Exhaust the budget: claim once more (attempts=2 < 3 would still
        # requeue, so push attempts to max and expire again).
        job.status = "running"
        job.attempts = 3
        job.lease_token = 7
        job.lease_expires_at = datetime.now(UTC) + timedelta(minutes=5)
        session.commit()
    finally:
        session.close()

    session = factory()
    try:
        job = session.get(IngestionJob, job_id)
        job.lease_expires_at = datetime.now(UTC) - timedelta(seconds=5)
        session.commit()
    finally:
        session.close()

    assert reap_expired_jobs(factory) == 1
    session = factory()
    try:
        job = session.get(IngestionJob, job_id)
        assert job.status == "failed"
        assert job.finished_at is not None
        paper = session.get(Paper, paper_id)
        assert paper.status == "failed"
        assert paper.error.startswith("lease_expired:")
    finally:
        session.close()


def test_unexpired_lease_is_not_reaped(db, settings):
    _, factory = db
    _paper_id, job_id = _seed_job(factory, settings, status="running", attempts=1)
    assert reap_expired_jobs(factory) == 0
    session = factory()
    try:
        assert session.get(IngestionJob, job_id).status == "running"
    finally:
        session.close()


# -- fencing --------------------------------------------------------------------


def test_stale_attempt_cannot_overwrite_newer_result(db, bundle, settings):
    _engine, factory = db
    _paper_id, job_id = _seed_job(factory, settings)
    services = bundle.app_services()
    worker = IngestionWorker(factory, services, settings)

    # Attempt A claims (token 1) and its lease expires.
    claim_a = claim_next_job(factory, "worker-a", lease_seconds=60)
    assert claim_a is not None and claim_a.lease_token == 1
    session = factory()
    try:
        job = session.get(IngestionJob, job_id)
        job.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        session.commit()
    finally:
        session.close()
    assert reap_expired_jobs(factory) == 1

    # Attempt B claims (token 2) and persists successfully.
    claim_b = claim_next_job(factory, "worker-b", lease_seconds=60)
    assert claim_b is not None and claim_b.lease_token == 2

    session = factory()
    try:
        paper = session.get(Paper, claim_b.paper_id)
        request_b = _request_for(paper, claim_b)
    finally:
        session.close()
    result_b = bundle.ingestion.process(request_b)
    worker._persist_claimed(claim_b, request_b, result_b, time.perf_counter())

    # Attempt A finishes late with its own result: fenced out, B intact.
    session = factory()
    try:
        paper = session.get(Paper, claim_a.paper_id)
        request_a = _request_for(paper, claim_a)
    finally:
        session.close()
    result_a = bundle.ingestion.process(request_a)
    result_a.chunks = result_a.chunks[:1]  # distinguishable stale payload
    worker._persist_claimed(claim_a, request_a, result_a, time.perf_counter())

    session = factory()
    try:
        job = session.get(IngestionJob, job_id)
        assert job.status == "succeeded"
        settled = session.get(Paper, claim_b.paper_id)
        assert settled.status == "ready"
        from app.models import Chunk

        count = session.scalar(
            select(func.count(Chunk.id)).where(Chunk.paper_id == claim_b.paper_id)
        )
        assert count == 2  # B's chunks, not A's truncated stale result
    finally:
        session.close()


def _request_for(paper, claimed):
    from app.interfaces import IngestionRequest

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


# -- deletion / cascade ---------------------------------------------------------


def test_delete_rejected_while_job_active_then_cascades(client, bundle, db_session):
    bundle.ingestion.delay = 1.5
    added = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    paper_id = added.json()["paper_id"]
    assert bundle.ingestion.started.wait(10)

    rejected = client.delete(f"/api/v1/library/papers/{paper_id}")
    assert rejected.status_code == 409
    assert rejected.json()["error"]["details"]["job_id"] == added.json()["job_id"]

    assert wait_for_paper(client, paper_id)["status"] == "ready"
    deleted = client.delete(f"/api/v1/library/papers/{paper_id}")
    assert deleted.status_code == 204
    db_session.expire_all()
    assert db_session.query(IngestionJob).count() == 0
    assert db_session.get(Paper, uuid.UUID(paper_id)) is None


# -- worker disabled / manual drain ----------------------------------------------


def test_worker_disabled_leaves_job_queued_until_manual_drain(db, bundle, settings):
    _engine, factory = db
    settings.ingestion_worker_enabled = False
    session = factory()
    try:
        service = LibraryService(session, bundle.app_services(), settings)
        response = service.add_paper("2401.00001")
    finally:
        session.close()
    assert response.status == "queued"
    assert len(bundle.ingestion.calls) == 0

    worker = IngestionWorker(factory, bundle.app_services(), settings)
    assert worker.drain_until_idle(timeout=10) == 1
    assert len(bundle.ingestion.calls) == 1

    session = factory()
    try:
        assert session.get(Paper, response.paper_id).status == "ready"
        assert session.get(IngestionJob, response.job_id).status == "succeeded"
    finally:
        session.close()


def test_multiple_papers_queue_and_process_in_order(client, bundle):
    bundle.discovery.papers.append(sample_paper("2401.00002"))
    bundle.discovery.papers.append(sample_paper("2401.00003"))
    ids = []
    for external_id in ("2401.00001", "2401.00002", "2401.00003"):
        response = client.post(
            "/api/v1/library/papers", json={"external_id": external_id}
        )
        assert response.status_code == 202, response.text
        ids.append(response.json()["paper_id"])
    for paper_id in ids:
        assert wait_for_paper(client, paper_id)["status"] == "ready"
    assert len(bundle.ingestion.calls) == 3
    assert [call.external_id for call in bundle.ingestion.calls] == [
        "2401.00001",
        "2401.00002",
        "2401.00003",
    ]
