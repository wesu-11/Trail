"""Durable PostgreSQL-backed ingestion queue and in-process worker.

Design (Task 3): the ``ingestion_jobs`` table is the queue.  Workers claim
jobs with ``FOR UPDATE SKIP LOCKED`` on PostgreSQL (plus a conditional
``UPDATE ... WHERE status='queued'`` guard, which is also what makes the
claim atomic on SQLite test databases), stamp a lease and a fencing token,
then run the whole pipeline **in this process** — sharing the one already
loaded ``MiniLMEmbedder`` with Search/Ask instead of forking a child that
loads a second torch/MiniLM copy per paper.  No database transaction is
held during download/extraction/embedding; persistence is a short fenced
transaction that commits the job's terminal state and the paper's new
document atomically, so a reclaimed (stale) attempt can never overwrite a
newer attempt's result.

Crash recovery is lease-based: a running job whose lease expires is
requeued (or failed, once attempts are exhausted) by the reaper, at
startup and periodically.  Shutdown cancels the in-flight job cooperatively
and requeues its lease instead of failing the paper.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.config import Settings
from app.interfaces import AppServices, IngestionRequest, PipelineError
from app.models import IngestionJob, Paper
from app.schemas.library import IngestionJobInfo

logger = logging.getLogger("trail.ingestion")

ACTIVE_JOB_STATUSES = ("queued", "running")
_MAX_CLAIM_ATTEMPTS = 5
_ERROR_MESSAGE_LIMIT = 300
_ERROR_DETAIL_LIMIT = 1000


def _now() -> datetime:
    return datetime.now(UTC)


def _as_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _bind_now(session: Session) -> datetime:
    """Current time in the representation the bound dialect stores.

    PostgreSQL ``timestamptz`` takes aware values; SQLite ``DATETIME``
    comparisons are lexicographic, so test databases store naive UTC.
    Mixing the two makes ``run_after``/lease comparisons unreliable.
    """

    now = _now()
    dialect = session.get_bind().dialect.name if session.get_bind() else ""
    if dialect == "sqlite":
        return now.replace(tzinfo=None)
    return now


# Public alias for enqueue-side timestamps (LibraryService).
bind_now = _bind_now


def _sanitize_message(message: str | None, *, fallback: str) -> str:
    cleaned = " ".join((message or "").split()).strip()
    if not cleaned:
        return fallback
    return cleaned[:_ERROR_MESSAGE_LIMIT]


def job_info(job: IngestionJob) -> IngestionJobInfo:
    return IngestionJobInfo(
        job_id=job.id,
        paper_id=job.paper_id,
        status=job.status,  # type: ignore[arg-type]
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        force=bool(job.force),
        enqueued_at=_as_aware(job.enqueued_at),
        started_at=_as_aware(job.started_at),
        finished_at=_as_aware(job.finished_at),
        run_after=_as_aware(job.run_after),
        last_error_code=job.last_error_code,
        last_error=job.last_error,
        processing_time_ms=job.processing_time_ms,
    )


def active_job_for_paper(session: Session, paper_id: uuid.UUID) -> IngestionJob | None:
    return session.scalar(
        select(IngestionJob)
        .where(
            IngestionJob.paper_id == paper_id,
            IngestionJob.status.in_(ACTIVE_JOB_STATUSES),
        )
        .order_by(IngestionJob.enqueued_at.desc())
    )


def latest_job_for_paper(session: Session, paper_id: uuid.UUID) -> IngestionJob | None:
    return session.scalar(
        select(IngestionJob)
        .where(IngestionJob.paper_id == paper_id)
        .order_by(IngestionJob.enqueued_at.desc())
    )


@dataclass(frozen=True)
class ClaimedJob:
    job_id: uuid.UUID
    paper_id: uuid.UUID
    session_id: uuid.UUID | None
    lease_token: int
    attempts: int
    max_attempts: int
    force: bool
    target_index_version: str
    enqueued_at: datetime | None
    worker_id: str


def claim_next_job(
    session_factory: Callable[[], Session],
    worker_id: str,
    *,
    lease_seconds: float,
) -> ClaimedJob | None:
    """Atomically claim the oldest due queued job (short transaction)."""

    for _ in range(_MAX_CLAIM_ATTEMPTS):
        claimed, lost_race = _claim_once(
            session_factory, worker_id, lease_seconds=lease_seconds
        )
        if claimed is not None:
            return claimed
        if not lost_race:
            return None
    return None


def _claim_once(
    session_factory: Callable[[], Session],
    worker_id: str,
    *,
    lease_seconds: float,
) -> tuple[ClaimedJob | None, bool]:
    """One claim try; the bool reports a lost race worth retrying."""

    session = session_factory()
    try:
        now = _bind_now(session)
        dialect = session.get_bind().dialect.name if session.get_bind() else ""
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.status == "queued",
                IngestionJob.run_after <= now,
                IngestionJob.attempts < IngestionJob.max_attempts,
            )
            .order_by(
                IngestionJob.priority.desc(),
                IngestionJob.run_after.asc(),
                IngestionJob.enqueued_at.asc(),
            )
        )
        if dialect == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)
        candidate = session.scalars(stmt.limit(1)).first()
        if candidate is None:
            session.rollback()
            return None, False

        candidate_id = candidate.id
        candidate_attempts = candidate.attempts
        candidate_token = candidate.lease_token
        candidate_paper_id = candidate.paper_id
        candidate_started_at = candidate.started_at
        candidate_enqueued_at = candidate.enqueued_at
        candidate_force = bool(candidate.force)
        candidate_target = candidate.target_index_version
        candidate_max_attempts = candidate.max_attempts

        updated = session.execute(
            update(IngestionJob)
            .where(
                IngestionJob.id == candidate_id,
                IngestionJob.status == "queued",
                IngestionJob.lease_token == candidate_token,
            )
            .values(
                status="running",
                attempts=candidate_attempts + 1,
                claimed_by=worker_id,
                lease_token=candidate_token + 1,
                lease_expires_at=now + timedelta(seconds=lease_seconds),
                started_at=candidate_started_at or now,
            )
            .execution_options(synchronize_session=False)
        )
        if updated.rowcount != 1:
            session.rollback()
            return None, True

        paper_stmt = select(Paper).where(Paper.id == candidate_paper_id)
        if dialect == "postgresql":
            paper_stmt = paper_stmt.with_for_update()
        paper = session.scalar(paper_stmt.execution_options(populate_existing=True))
        if paper is None:
            # Paper deleted concurrently: cancel the job instead of
            # processing work nobody owns any more.
            session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == candidate_id,
                    IngestionJob.lease_token == candidate_token + 1,
                    IngestionJob.status == "running",
                )
                .values(
                    status="cancelled",
                    claimed_by=None,
                    lease_expires_at=None,
                    finished_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            session.commit()
            logger.info(
                "ingestion job cancelled job_id=%s reason=paper_deleted",
                candidate_id,
            )
            return None, True

        paper.status = "processing"
        paper.processing_started_at = now
        paper.error = None
        session.commit()
        return ClaimedJob(
            job_id=candidate_id,
            paper_id=candidate_paper_id,
            session_id=paper.session_id,
            lease_token=candidate_token + 1,
            attempts=candidate_attempts + 1,
            max_attempts=candidate_max_attempts,
            force=candidate_force,
            target_index_version=candidate_target,
            enqueued_at=_as_aware(candidate_enqueued_at),
            worker_id=worker_id,
        ), False
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reap_expired_jobs(
    session_factory: Callable[[], Session],
    *,
    now: datetime | None = None,
) -> int:
    """Requeue/failed running jobs whose lease expired. Returns the count."""

    probe = session_factory()
    try:
        dialect = probe.get_bind().dialect.name if probe.get_bind() else ""
    finally:
        probe.close()

    session = session_factory()
    try:
        now_db = _bind_now(session)
        if now is not None:
            now_db = now.replace(tzinfo=None) if dialect == "sqlite" else _as_aware(now)
        stmt = select(IngestionJob).where(
            IngestionJob.status == "running",
            IngestionJob.lease_expires_at < now_db,
        )
        if dialect == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)
        expired = session.scalars(stmt).all()
        snapshots = [
            (job.id, job.paper_id, job.lease_token, job.attempts, job.max_attempts)
            for job in expired
        ]
        session.rollback()
    finally:
        session.close()

    reaped = 0
    for job_id, paper_id, token, attempts, max_attempts in snapshots:
        terminal = attempts >= max_attempts
        session = session_factory()
        try:
            now_db = _bind_now(session)
            if now is not None:
                now_db = (
                    now.replace(tzinfo=None) if dialect == "sqlite" else _as_aware(now)
                )
            values: dict[str, Any] = {
                "claimed_by": None,
                "lease_expires_at": None,
                "last_error_code": "lease_expired",
                "last_error": ("lease_expired: previous attempt exceeded its lease")[
                    :_ERROR_DETAIL_LIMIT
                ],
            }
            if terminal:
                values.update(status="failed", finished_at=now_db)
            else:
                values.update(status="queued", run_after=now_db, finished_at=None)
            updated = session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == job_id,
                    IngestionJob.lease_token == token,
                    IngestionJob.status == "running",
                )
                .values(**values)
                .execution_options(synchronize_session=False)
            )
            if updated.rowcount != 1:
                session.rollback()
                continue
            paper = session.scalar(
                select(Paper)
                .where(Paper.id == paper_id)
                .execution_options(populate_existing=True)
            )
            if paper is not None and paper.status in ("queued", "processing"):
                if terminal:
                    paper.status = "failed"
                    paper.error = "lease_expired: previous attempt exceeded its lease"
                else:
                    paper.status = "queued"
                    paper.error = "lease_expired: previous attempt exceeded its lease"
                paper.processing_started_at = None
            session.commit()
            reaped += 1
            logger.warning(
                "ingestion job lease expired job_id=%s paper_id=%s "
                "attempt=%s/%s outcome=%s",
                job_id,
                paper_id,
                attempts,
                max_attempts,
                "failed" if terminal else "requeued",
            )
        except Exception:  # noqa: BLE001 - reaping one job must not stop the rest
            session.rollback()
            logger.exception("Failed to reap expired ingestion job %s", job_id)
        finally:
            session.close()
    return reaped


def reconcile_orphan_papers(session_factory: Callable[[], Session]) -> int:
    """Fail queued/processing papers that have no active job.

    Runs at worker startup: under the job queue every non-terminal paper
    has an active job created in the same transaction, so an orphan is the
    residue of a pre-queue or interrupted writer.  Failing it (retryable
    through the retry endpoint) beats leaving it stuck forever.
    """

    session = session_factory()
    try:
        active_paper_ids = select(IngestionJob.paper_id).where(
            IngestionJob.status.in_(ACTIVE_JOB_STATUSES)
        )
        orphans = session.scalars(
            select(Paper)
            .where(
                Paper.status.in_(("queued", "processing")),
                Paper.id.not_in(active_paper_ids),
            )
            .execution_options(populate_existing=True)
        ).all()
        count = 0
        for paper in orphans:
            paper.status = "failed"
            paper.error = (
                "interrupted: ingestion was interrupted before job tracking "
                "completed; retry to resume"
            )
            paper.processing_started_at = None
            count += 1
        if count:
            session.commit()
            logger.warning(
                "ingestion startup reconciliation failed %d orphan paper(s)", count
            )
        else:
            session.rollback()
        return count
    finally:
        session.close()


def _classify_failure(exc: BaseException) -> tuple[str, str, bool]:
    """Map a pipeline failure to (code, sanitized message, retryable)."""

    from app.errors import AppError
    from app.services.library_service import IngestionDeadlineExceeded

    if isinstance(exc, IngestionDeadlineExceeded):
        return "ingestion_timeout", "Ingestion deadline exceeded.", True
    if isinstance(exc, PipelineError):
        return (
            exc.code or "pipeline_failed",
            _sanitize_message(exc.message, fallback="Ingestion failed."),
            bool(exc.retryable),
        )
    if isinstance(exc, AppError):
        return (
            exc.code or "internal_error",
            _sanitize_message(exc.message, fallback="Ingestion failed."),
            getattr(exc, "retryable", exc.status_code >= 500),
        )
    # IngestionWorkerCrashed and anything unexpected: never leak raw
    # exception text (it can carry paths or payloads) to clients/logs-tail.
    logger.exception("Unexpected ingestion failure: %s", type(exc).__name__)
    return "internal_error", "Ingestion failed unexpectedly.", True


class IngestionWorker:
    """Polling worker loop(s) running the pipeline in the API process.

    Sharing the process means sharing the one loaded embedder: no child
    process, no second MiniLM copy, no re-load per paper.  Concurrency is
    bounded by ``settings.ingestion_concurrency`` (1 in production) and the
    embedder's own inference semaphore still bounds concurrent encodes
    against Search/Ask.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session],
        services: AppServices,
        settings: Settings,
        *,
        worker_id: str | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._services = services
        self._settings = settings
        self.worker_id = worker_id or (f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}")
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._currents: set[ClaimedJob] = set()
        self._active_cancels: set[threading.Event] = set()
        self._registry_key: int | None = None

    # -- lifecycle --------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return bool(getattr(self._settings, "ingestion_worker_enabled", True))

    @property
    def is_running(self) -> bool:
        return any(thread.is_alive() for thread in self._threads)

    def start(self) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self.is_running:
                return True
            self._stop_event.clear()
        try:
            reconcile_orphan_papers(self._session_factory)
        except Exception:  # noqa: BLE001 - startup sweep is best-effort
            logger.exception("Startup orphan-paper reconciliation failed")
        try:
            reap_expired_jobs(self._session_factory)
        except Exception:  # noqa: BLE001
            logger.exception("Startup lease reaping failed")
        concurrency = max(1, int(self._settings.ingestion_concurrency))
        with self._lock:
            # Re-check under the lock and start inside it: a concurrent
            # wake() from a request thread must not spawn a second set of
            # loops (the pre-lock check alone races with thread startup).
            if any(thread.is_alive() for thread in self._threads):
                return True
            self._threads = [
                threading.Thread(
                    target=self._loop,
                    args=(f"{self.worker_id}#{index}",),
                    name=f"ingestion-worker-{index}",
                    daemon=True,
                )
                for index in range(concurrency)
            ]
            threads = list(self._threads)
            for thread in threads:
                thread.start()
        logger.info(
            "ingestion worker started worker_id=%s concurrency=%s",
            self.worker_id,
            concurrency,
        )
        return True

    def ensure_started(self) -> bool:
        return self.start()

    def wake(self) -> None:
        if self.enabled:
            self.start()
            self._wake_event.set()

    def stop(self, *, grace_seconds: float | None = None) -> None:
        grace = (
            self._settings.ingestion_shutdown_grace_seconds
            if grace_seconds is None
            else grace_seconds
        )
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            cancels = list(self._active_cancels)
            currents = list(self._currents)
            threads = list(self._threads)
        for cancel in cancels:
            cancel.set()
        deadline = time.monotonic() + max(0.0, grace)
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)
        if any(thread.is_alive() for thread in threads):
            # Threads stuck in uninterruptible stages (e.g. a single
            # pdfplumber page) are daemon threads; requeue their leases so
            # the next process retries instead of seeing a failed paper.
            for claimed in currents:
                try:
                    self._requeue_claimed(claimed, code="worker_shutdown")
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "Failed to requeue ingestion job %s on shutdown",
                        claimed.job_id,
                    )
            logger.warning(
                "ingestion worker shutdown grace expired; %d thread(s) "
                "abandoned (daemon), in-flight leases requeued",
                sum(1 for thread in threads if thread.is_alive()),
            )
        self._unregister()

    def run_once(self) -> bool:
        """Claim and process at most one job synchronously (tests/manual)."""

        claimed = claim_next_job(
            self._session_factory,
            self.worker_id,
            lease_seconds=self._settings.ingestion_lease_seconds,
        )
        if claimed is None:
            return False
        self._process_claimed(claimed)
        return True

    def drain_until_idle(self, timeout: float = 10.0) -> int:
        """Process jobs until the queue is empty (tests/manual)."""

        deadline = time.monotonic() + timeout
        processed = 0
        while time.monotonic() < deadline:
            if not self.run_once():
                break
            processed += 1
        return processed

    # -- loop -------------------------------------------------------------

    def _loop(self, worker_id: str) -> None:
        last_reap = 0.0
        while not self._stop_event.is_set():
            reaper_interval = self._settings.ingestion_reaper_interval_seconds
            if time.monotonic() - last_reap >= reaper_interval:
                last_reap = time.monotonic()
                try:
                    reap_expired_jobs(self._session_factory)
                except Exception:  # noqa: BLE001
                    logger.exception("Ingestion lease reaper failed")
            try:
                claimed = claim_next_job(
                    self._session_factory,
                    worker_id,
                    lease_seconds=self._settings.ingestion_lease_seconds,
                )
            except Exception:  # noqa: BLE001 - DB hiccups must not kill the loop
                logger.exception("Ingestion job claim failed")
                self._wait_poll()
                continue
            if claimed is None:
                self._wait_poll()
                continue
            try:
                self._process_claimed(claimed)
            except Exception:  # noqa: BLE001 - _process_claimed records failures itself
                logger.exception(
                    "Ingestion worker crashed processing job %s", claimed.job_id
                )

    def _wait_poll(self) -> None:
        self._wake_event.wait(
            timeout=max(0.01, self._settings.ingestion_poll_interval_seconds)
        )
        self._wake_event.clear()

    # -- job processing ---------------------------------------------------

    def _process_claimed(self, claimed: ClaimedJob) -> None:

        cancel_event = threading.Event()
        if self._stop_event.is_set():
            cancel_event.set()
        with self._lock:
            self._currents.add(claimed)
            self._active_cancels.add(cancel_event)
        started = time.perf_counter()
        try:
            snapshot = self._load_paper_snapshot(claimed)
            if snapshot is None:
                self._cancel_claimed(claimed)
                return
            paper_id, session_id, external_id, pdf_url, title, authors = snapshot
            if session_id != claimed.session_id:
                logger.warning(
                    "ingestion job ownership mismatch job_id=%s; cancelling",
                    claimed.job_id,
                )
                self._cancel_claimed(claimed)
                return
            # Time since the job was first enqueued.  On attempts > 1 this
            # includes the previous attempt and the retry backoff, so it is
            # deliberately not labelled "queue wait".
            since_enqueued_ms = None
            if claimed.enqueued_at is not None:
                since_enqueued_ms = int(
                    (_now() - claimed.enqueued_at).total_seconds() * 1000
                )
            logger.info(
                "ingestion job claimed job_id=%s paper_id=%s attempt=%s/%s "
                "since_enqueued_ms=%s force=%s worker=%s",
                claimed.job_id,
                paper_id,
                claimed.attempts,
                claimed.max_attempts,
                since_enqueued_ms,
                claimed.force,
                claimed.worker_id,
            )
            if not pdf_url:
                self._record_failure(
                    claimed,
                    code="missing_pdf",
                    message="No PDF URL available for this paper.",
                    retryable=False,
                )
                return

            request = IngestionRequest(
                paper_id=paper_id,
                document_id=uuid.uuid4(),
                external_id=external_id,
                pdf_url=pdf_url,
                title=title,
                authors=list(authors or []),
                data_dir=self._settings.data_dir,
                deadline_seconds=self._settings.ingestion_deadline_seconds,
                cancel_event=cancel_event,
            )
            try:
                result = self._services.rag.ingestion.process(request)
            except Exception as exc:  # noqa: BLE001 - failures become job state
                if self._stop_event.is_set():
                    self._requeue_claimed(claimed, code="worker_shutdown")
                    return
                code, message, retryable = _classify_failure(exc)
                self._record_failure(
                    claimed, code=code, message=message, retryable=retryable
                )
                return

            self._persist_claimed(claimed, request, result, started)
        finally:
            with self._lock:
                self._currents.discard(claimed)
                self._active_cancels.discard(cancel_event)

    def _load_paper_snapshot(
        self, claimed: ClaimedJob
    ) -> tuple[uuid.UUID, uuid.UUID | None, str, str | None, str, list[Any]] | None:
        session = self._session_factory()
        try:
            paper = session.scalar(select(Paper).where(Paper.id == claimed.paper_id))
            if paper is None:
                return None
            return (
                paper.id,
                paper.session_id,
                paper.external_id,
                paper.pdf_url,
                paper.title,
                list(paper.authors or []),
            )
        finally:
            session.close()

    def _persist_claimed(
        self,
        claimed: ClaimedJob,
        request: IngestionRequest,
        result: Any,
        started: float,
    ) -> None:
        from app.interfaces import IngestionError
        from app.services.library_service import LibraryService

        session = self._session_factory()
        try:
            service = LibraryService(
                session,
                self._services,
                self._settings,
                research_session_id=claimed.session_id,
            )
            try:
                service._validate_result(result)
            except IngestionError as exc:
                session.rollback()
                self._record_failure(
                    claimed,
                    code=exc.code or "ingestion_failed",
                    message=_sanitize_message(
                        exc.message, fallback="Ingestion result was invalid."
                    ),
                    retryable=bool(exc.retryable),
                )
                return

            persist_started = time.perf_counter()
            now_db = _bind_now(session)
            fenced = session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == claimed.job_id,
                    IngestionJob.lease_token == claimed.lease_token,
                    IngestionJob.status == "running",
                )
                .values(
                    status="succeeded",
                    finished_at=now_db,
                    claimed_by=None,
                    lease_expires_at=None,
                    last_error_code=None,
                    last_error=None,
                    processing_time_ms=result.processing_time_ms,
                )
                .execution_options(synchronize_session=False)
            )
            if fenced.rowcount != 1:
                session.rollback()
                logger.warning(
                    "ingestion job persist fenced out job_id=%s "
                    "reason=lease_token_mismatch (stale attempt discarded)",
                    claimed.job_id,
                )
                return
            paper = session.scalar(
                select(Paper)
                .where(Paper.id == claimed.paper_id, service._session_condition())
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            if paper is None:
                session.rollback()
                logger.warning(
                    "ingestion job persist paper missing job_id=%s", claimed.job_id
                )
                self._cancel_claimed(claimed)
                return
            service._persist_result(paper, request, result, commit=False)
            session.commit()
            logger.info(
                "ingestion job succeeded job_id=%s paper_id=%s chunks=%s "
                "persist_ms=%s total_ms=%s",
                claimed.job_id,
                claimed.paper_id,
                len(result.chunks),
                int((time.perf_counter() - persist_started) * 1000),
                int((time.perf_counter() - started) * 1000),
            )
        except Exception:  # noqa: BLE001 - persistence failures are job failures
            session.rollback()
            logger.exception(
                "Failed to persist ingestion result job_id=%s", claimed.job_id
            )
            if self._stop_event.is_set():
                self._requeue_claimed(claimed, code="worker_shutdown")
                return
            self._record_failure(
                claimed,
                code="persistence_failed",
                message="Failed to store ingestion result.",
                retryable=True,
            )
        finally:
            session.close()

    # -- fenced terminal writes ------------------------------------------

    def _record_failure(
        self, claimed: ClaimedJob, *, code: str, message: str, retryable: bool
    ) -> None:
        terminal = (not retryable) or claimed.attempts >= claimed.max_attempts
        session = self._session_factory()
        try:
            now_db = _bind_now(session)
            detail = f"{code}: {message}"[:_ERROR_DETAIL_LIMIT]
            values: dict[str, Any] = {
                "claimed_by": None,
                "lease_expires_at": None,
                "last_error_code": code,
                "last_error": detail,
            }
            if terminal:
                values.update(status="failed", finished_at=now_db)
            else:
                backoff = min(
                    self._settings.ingestion_retry_max_backoff_seconds,
                    self._settings.ingestion_retry_backoff_seconds
                    * (2 ** max(0, claimed.attempts - 1)),
                )
                values.update(
                    status="queued",
                    run_after=now_db + timedelta(seconds=backoff),
                    finished_at=None,
                )
            updated = session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == claimed.job_id,
                    IngestionJob.lease_token == claimed.lease_token,
                    IngestionJob.status == "running",
                )
                .values(**values)
                .execution_options(synchronize_session=False)
            )
            if updated.rowcount != 1:
                session.rollback()
                logger.warning(
                    "ingestion job failure fenced out job_id=%s code=%s",
                    claimed.job_id,
                    code,
                )
                return
            paper = session.scalar(
                select(Paper)
                .where(Paper.id == claimed.paper_id)
                .execution_options(populate_existing=True)
            )
            if paper is not None:
                paper.status = "failed" if terminal else "queued"
                paper.error = detail
                paper.processing_started_at = None
            session.commit()
            logger.info(
                "ingestion job failed job_id=%s paper_id=%s code=%s "
                "retryable=%s terminal=%s attempt=%s/%s",
                claimed.job_id,
                claimed.paper_id,
                code,
                retryable,
                terminal,
                claimed.attempts,
                claimed.max_attempts,
            )
        except Exception:  # noqa: BLE001 - the reaper will reclaim the lease
            session.rollback()
            logger.exception(
                "Failed to record ingestion failure job_id=%s", claimed.job_id
            )
        finally:
            session.close()

    def _requeue_claimed(self, claimed: ClaimedJob, *, code: str) -> None:
        session = self._session_factory()
        try:
            now_db = _bind_now(session)
            terminal = claimed.attempts >= claimed.max_attempts
            detail = f"{code}: ingestion interrupted; retry to resume"
            values: dict[str, Any] = {
                "claimed_by": None,
                "lease_expires_at": None,
                "last_error_code": code,
                "last_error": detail[:_ERROR_DETAIL_LIMIT],
            }
            if terminal:
                values.update(status="failed", finished_at=now_db)
            else:
                values.update(status="queued", run_after=now_db, finished_at=None)
            updated = session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == claimed.job_id,
                    IngestionJob.lease_token == claimed.lease_token,
                    IngestionJob.status == "running",
                )
                .values(**values)
                .execution_options(synchronize_session=False)
            )
            if updated.rowcount != 1:
                session.rollback()
                return
            paper = session.scalar(
                select(Paper)
                .where(Paper.id == claimed.paper_id)
                .execution_options(populate_existing=True)
            )
            if paper is not None and paper.status == "processing":
                paper.status = "failed" if terminal else "queued"
                paper.error = detail[:_ERROR_DETAIL_LIMIT]
                paper.processing_started_at = None
            session.commit()
            logger.info(
                "ingestion job requeued job_id=%s reason=%s terminal=%s",
                claimed.job_id,
                code,
                terminal,
            )
        finally:
            session.close()

    def _cancel_claimed(self, claimed: ClaimedJob) -> None:
        session = self._session_factory()
        try:
            now_db = _bind_now(session)
            session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == claimed.job_id,
                    IngestionJob.lease_token == claimed.lease_token,
                    IngestionJob.status == "running",
                )
                .values(
                    status="cancelled",
                    claimed_by=None,
                    lease_expires_at=None,
                    finished_at=now_db,
                )
                .execution_options(synchronize_session=False)
            )
            session.commit()
        finally:
            session.close()

    def _unregister(self) -> None:
        if self._registry_key is not None:
            with _WORKERS_LOCK:
                if _WORKERS.get(self._registry_key) is self:
                    del _WORKERS[self._registry_key]
            self._registry_key = None


_WORKERS: dict[int, IngestionWorker] = {}
_WORKERS_LOCK = threading.Lock()


def _engine_key(session_factory: Callable[[], Session]) -> int:
    try:
        probe = session_factory()
        try:
            bind = probe.get_bind()
        finally:
            probe.close()
        if bind is not None:
            return id(bind)
    except Exception:  # noqa: BLE001 - fall back to factory identity
        pass
    return id(session_factory)


def get_or_create_worker(
    session_factory: Callable[[], Session],
    services: AppServices,
    settings: Settings,
) -> IngestionWorker:
    """Return the process-wide worker for this session factory's engine.

    One worker per engine keeps direct ``LibraryService`` calls (which have
    no app instance) and the FastAPI lifespan sharing a single polling
    loop instead of spawning a thread per request.
    """

    key = _engine_key(session_factory)
    with _WORKERS_LOCK:
        existing = _WORKERS.get(key)
        if existing is not None:
            return existing
        worker = IngestionWorker(session_factory, services, settings)
        worker._registry_key = key
        _WORKERS[key] = worker
        return worker


def stop_all_workers(grace_seconds: float = 1.0) -> None:
    with _WORKERS_LOCK:
        workers = list(_WORKERS.values())
        _WORKERS.clear()
    for worker in workers:
        try:
            worker.stop(grace_seconds=grace_seconds)
        except Exception:  # noqa: BLE001 - test/teardown cleanup
            logger.exception("Failed to stop ingestion worker during cleanup")
