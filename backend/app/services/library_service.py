from __future__ import annotations

import logging
import multiprocessing
import pickle
import signal
import sys
import threading
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload, sessionmaker

from app.config import (
    MINILM_EMBEDDING_DIM,
    MINILM_EMBEDDING_MODEL,
    Settings,
)
from app.discovery import normalize_external_id
from app.errors import (
    AppError,
    BadRequestError,
    ConflictError,
    IndexVersionMismatchError,
    NotFoundError,
    PaperNotFoundError,
    PaperProcessingError,
)
from app.interfaces import (
    AppServices,
    IngestionError,
    IngestionRequest,
    IngestionResult,
    PipelineError,
)
from app.models import Answer, Chunk, Document, IngestionJob, Paper, Query
from app.schemas.library import (
    AddPaperResponse,
    DocumentInfo,
    IngestionJobInfo,
    PaperDetail,
    PaperListResponse,
    PaperSummary,
)
from app.services.ingestion_worker import (
    active_job_for_paper,
    bind_now,
    get_or_create_worker,
    job_info,
    latest_job_for_paper,
)

CHUNK_NAMESPACE = uuid.UUID("6f0f3e5c-2d4a-5b6e-8c9d-0a1b2c3d4e5f")
logger = logging.getLogger("trail.ingestion")


class IngestionDeadlineExceeded(Exception):
    def __init__(
        self,
        *,
        deadline_seconds: float | None = None,
        elapsed_seconds: float | None = None,
    ) -> None:
        self.deadline_seconds = deadline_seconds
        self.elapsed_seconds = elapsed_seconds
        super().__init__("Ingestion deadline exceeded.")


class IngestionWorkerCrashed(Exception):
    """The worker failed outside the ingestion error contract.

    ``details`` always carries whatever the parent could observe about the
    worker (exit code, terminating signal, serialization cause), so a crash is
    never reported as a bare ``EOFError``.
    """

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(message)


class IngestionRegistry:
    """Tracks the (at most one) in-flight ingestion.

    Ingestion is globally exclusive, not just per paper: each worker child
    loads its own copy of the embedding model, so two concurrent ingestions
    (plus a possibly loaded parent model) do not fit a 1 GB host.  A second
    begin attempt for any paper is rejected until the worker finishes.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: set[uuid.UUID] = set()

    def try_begin(self, paper_id: uuid.UUID) -> bool:
        with self._lock:
            if self._active:
                return False
            self._active.add(paper_id)
            return True

    def end(self, paper_id: uuid.UUID) -> None:
        with self._lock:
            self._active.discard(paper_id)

    def is_active(self, paper_id: uuid.UUID) -> bool:
        with self._lock:
            return paper_id in self._active

    def active_ids(self) -> set[uuid.UUID]:
        with self._lock:
            return set(self._active)

    def wait_until_idle(self, paper_id: uuid.UUID, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.is_active(paper_id):
                return True
            time.sleep(0.01)
        return not self.is_active(paper_id)

    def clear(self) -> None:
        with self._lock:
            self._active.clear()


INGESTION_REGISTRY = IngestionRegistry()


def _now() -> datetime:
    return datetime.now(UTC)


def _as_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _worker_context():
    if sys.platform.startswith("linux"):
        if "forkserver" in multiprocessing.get_all_start_methods():
            return multiprocessing.get_context("forkserver")
    return multiprocessing.get_context("spawn")


def _portable_details(details: Any) -> dict[str, Any]:
    """Details that always survive pickling to the parent.

    Exception details are normally plain JSON-ish values, but an arbitrary
    exception may carry a lock, socket or tensor.  Sending the raw object would
    make the whole error message unpicklable and turn it into an EOFError.
    """

    if details is None:
        return {}
    if not isinstance(details, dict):
        return {"value": repr(details)}
    try:
        pickle.dumps(details)
    except Exception:  # noqa: BLE001 - any pickling failure degrades to reprs
        return {str(key): repr(value) for key, value in details.items()}
    return dict(details)


def _error_category(exc: BaseException) -> str:
    """Which error contract (if any) the child exception belongs to."""

    if isinstance(exc, AppError):
        return "app"
    if isinstance(exc, PipelineError):
        return "pipeline"
    return "other"


def _worker_error_payload(exc: BaseException) -> dict[str, Any]:
    """A picklable description of a child exception, traceback included."""

    return {
        "kind": "ingestion_worker_error",
        "version": 1,
        "category": _error_category(exc),
        "exception_type": type(exc).__name__,
        "exception_module": type(exc).__module__,
        "message": str(exc) or type(exc).__name__,
        "code": str(getattr(exc, "code", "") or ""),
        "retryable": bool(getattr(exc, "retryable", False)),
        "status_code": getattr(exc, "status_code", None),
        "details": _portable_details(getattr(exc, "details", None)),
        # Bounded: a runaway traceback must not fill the pipe.
        "traceback": "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )[-8000:],
    }


def _ingestion_child(conn, control, fn, request: IngestionRequest) -> None:
    cancel_event = threading.Event()
    request.cancel_event = cancel_event

    def watch_for_cancel() -> None:
        try:
            while True:
                message = control.recv()
                if message == "cancel":
                    cancel_event.set()
                    return
        except (EOFError, OSError):
            return

    threading.Thread(
        target=watch_for_cancel,
        name="ingestion-cancel-listener",
        daemon=True,
    ).start()
    try:
        try:
            payload = ("ok", fn(request))
        except BaseException as exc:  # noqa: BLE001
            # Always leave the traceback in the parent's stderr (the parent
            # inherits it), even if the pipe is gone.
            traceback.print_exception(
                type(exc), exc, exc.__traceback__, file=sys.stderr
            )
            payload = ("error", _worker_error_payload(exc))
        try:
            conn.send(payload)
        except BaseException as exc:  # noqa: BLE001
            # The result or the exception could not be serialized/sent.  Try a
            # minimal textual error before closing, so the parent does not
            # only see EOF.
            traceback.print_exception(
                type(exc), exc, exc.__traceback__, file=sys.stderr
            )
            fallback = IngestionWorkerCrashed(
                "The ingestion worker could not send its result.",
                details={
                    "stage": "send",
                    "cause": type(exc).__name__,
                    "error": str(exc)[:1000],
                },
            )
            try:
                conn.send(("error", _worker_error_payload(fallback)))
            except BaseException:  # noqa: BLE001 - the pipe is unusable
                pass
    finally:
        control.close()
        conn.close()


def _finish_worker(process, on_finished) -> None:
    try:
        process.join()
        process.close()
    finally:
        # The registry entry must be released even if the process object is
        # already gone; otherwise the paper is stuck in "processing" forever.
        on_finished()


def _release_when_stopped(process, on_finished) -> None:
    if not process.is_alive():
        _finish_worker(process, on_finished)
        return

    threading.Thread(
        target=_finish_worker,
        args=(process, on_finished),
        name="ingestion-reaper",
        daemon=True,
    ).start()


def _stop_worker(
    process,
    cancel_sender,
    cancel_grace: float,
    kill_grace: float,
) -> None:
    try:
        cancel_sender.send("cancel")
    except (BrokenPipeError, EOFError, OSError, ValueError):
        pass
    process.join(cancel_grace)
    if process.is_alive():
        process.terminate()
        process.join(kill_grace)
    if process.is_alive():
        process.kill()
        process.join(kill_grace)


def _signal_name(number: int) -> str | None:
    try:
        return signal.Signals(number).name
    except ValueError:
        return None


def _exit_details(exitcode: int | None) -> dict[str, Any]:
    details: dict[str, Any] = {"worker_exit_code": exitcode}
    if exitcode is not None and exitcode < 0:
        details["worker_terminated_by_signal"] = True
        details["worker_signal"] = _signal_name(-exitcode)
    return details


def _exit_summary(exitcode: int | None) -> str:
    if exitcode is None:
        return "worker still running"
    if exitcode < 0:
        name = _signal_name(-exitcode)
        return f"exit code {exitcode}" + (f", signal {name}" if name else "")
    return f"exit code {exitcode}"


def _raise_worker_error(payload: Any, *, exitcode: int | None) -> None:
    """Re-raise a child failure in the parent with its original semantics."""

    # Older workers sent the exception object itself.
    if isinstance(payload, BaseException):
        raise payload
    if not isinstance(payload, dict):
        raise IngestionWorkerCrashed(
            "The ingestion worker returned an unreadable error.",
            details={"payload": repr(payload)[:500], **_exit_details(exitcode)},
        )
    message = str(payload.get("message") or "Ingestion worker failed.")
    code = str(payload.get("code") or "")
    details = dict(payload.get("details") or {})
    details["worker_exception_type"] = payload.get("exception_type")
    details["worker_exception_module"] = payload.get("exception_module")
    details.update(_exit_details(exitcode))
    if payload.get("traceback"):
        details["worker_traceback"] = payload["traceback"]
    category = payload.get("category")
    if category == "app":
        # Preserve AppError status semantics (e.g. 503 unavailable, 422).
        raise AppError(
            message,
            code=code or None,
            status_code=payload.get("status_code") or None,
            details=details,
        )
    if code or category == "pipeline":
        # The child raised an ingestion-contract error: keep its code and
        # retryability so the API maps it exactly as before.
        raise IngestionError(
            message,
            code=code or "pipeline_failed",
            retryable=bool(payload.get("retryable")),
            details=details,
        )
    raise IngestionWorkerCrashed(message, details=details)


def _run_with_deadline(
    fn,
    request: IngestionRequest,
    deadline_seconds: float,
    *,
    cancel_grace_seconds: float,
    kill_grace_seconds: float,
    on_finished,
):
    context = _worker_context()
    receiver, sender = context.Pipe(duplex=False)
    cancel_receiver, cancel_sender = context.Pipe(duplex=True)
    process = context.Process(
        target=_ingestion_child,
        args=(sender, cancel_receiver, fn, request),
        name="ingestion-worker",
        daemon=True,
    )
    started = time.monotonic()
    try:
        process.start()
    except BaseException as exc:
        receiver.close()
        sender.close()
        cancel_receiver.close()
        cancel_sender.close()
        on_finished()
        if isinstance(exc, Exception):
            # e.g. the request or the pipeline is not picklable for the
            # worker: report that, instead of a generic 500 later.
            raise IngestionWorkerCrashed(
                "The ingestion worker could not be started.",
                details={
                    "stage": "start",
                    "cause": type(exc).__name__,
                    "error": str(exc)[:1000],
                },
            ) from exc
        raise
    sender.close()
    cancel_receiver.close()

    released = False
    try:
        if not receiver.poll(deadline_seconds):
            elapsed = time.monotonic() - started
            _stop_worker(
                process,
                cancel_sender,
                cancel_grace_seconds,
                kill_grace_seconds,
            )
            _release_when_stopped(process, on_finished)
            released = True
            raise IngestionDeadlineExceeded(
                deadline_seconds=deadline_seconds,
                elapsed_seconds=elapsed,
            )
        try:
            message = receiver.recv()
        except EOFError as exc:
            # Every write end closed without a complete message.  Stop any
            # lingering worker, then report *why* it died (exit code/signal)
            # instead of surfacing a bare EOFError.
            _stop_worker(
                process,
                cancel_sender,
                cancel_grace_seconds,
                kill_grace_seconds,
            )
            exitcode = process.exitcode
            _release_when_stopped(process, on_finished)
            released = True
            raise IngestionWorkerCrashed(
                "The ingestion worker exited without returning a result "
                f"({_exit_summary(exitcode)}).",
                details={
                    "stage": "receive",
                    "cause": "EOFError",
                    **_exit_details(exitcode),
                },
            ) from exc
        except Exception as exc:
            _stop_worker(
                process,
                cancel_sender,
                cancel_grace_seconds,
                kill_grace_seconds,
            )
            exitcode = process.exitcode
            _release_when_stopped(process, on_finished)
            released = True
            raise IngestionWorkerCrashed(
                "The ingestion worker returned an unreadable result.",
                details={
                    "stage": "receive",
                    "cause": type(exc).__name__,
                    "error": str(exc)[:1000],
                    **_exit_details(exitcode),
                },
            ) from exc

        process.join(kill_grace_seconds)
        exitcode = process.exitcode
        _release_when_stopped(process, on_finished)
        released = True

        if not (
            isinstance(message, tuple)
            and len(message) == 2
            and message[0] in {"ok", "error"}
        ):
            raise IngestionWorkerCrashed(
                "The ingestion worker returned a malformed message.",
                details={
                    "payload_type": type(message).__name__,
                    **_exit_details(exitcode),
                },
            )
        status, payload = message
        if status == "error":
            _raise_worker_error(payload, exitcode=exitcode)
        return payload
    except (IngestionWorkerCrashed, IngestionDeadlineExceeded):
        raise
    except BaseException:
        # Unexpected interruption (e.g. KeyboardInterrupt): never leave an
        # orphaned worker or a held registry entry behind.
        if not released:
            _stop_worker(
                process,
                cancel_sender,
                cancel_grace_seconds,
                kill_grace_seconds,
            )
            _release_when_stopped(process, on_finished)
        raise
    finally:
        receiver.close()
        cancel_sender.close()


class LibraryService:
    def __init__(
        self,
        session: Session,
        services: AppServices,
        settings: Settings,
        research_session_id: uuid.UUID | None = None,
        worker=None,
    ):
        self.session = session
        self.services = services
        self.settings = settings
        # Owning anonymous session for every paper lookup/creation. HTTP
        # routes always pass the middleware-resolved session; direct
        # service calls (tests/legacy tooling) omit it and scope to
        # NULL-session legacy rows instead of seeing every session's papers.
        self.research_session_id = research_session_id
        # Ingestion worker used to dispatch newly queued jobs.  HTTP routes
        # pass the app-owned worker; direct calls resolve the process-wide
        # worker for this session's engine lazily (see _dispatch_worker).
        self.worker = worker

    def _resolve_worker(self):
        if self.worker is not None:
            return self.worker
        if not getattr(self.settings, "ingestion_worker_enabled", True):
            return None
        bind = self.session.get_bind()
        if bind is None:
            return None
        factory = sessionmaker(bind=bind, autoflush=False, expire_on_commit=False)
        return get_or_create_worker(factory, self.services, self.settings)

    def _dispatch_worker(self) -> None:
        try:
            worker = self._resolve_worker()
            if worker is not None:
                worker.wake()
        except Exception:  # noqa: BLE001 - the job is durable; the poll loop picks it up
            logger.exception(
                "Failed to wake ingestion worker; queued job will be "
                "picked up on the next poll"
            )

    def _session_condition(self):
        if self.research_session_id is None:
            return Paper.session_id.is_(None)
        return Paper.session_id == self.research_session_id

    def _is_own(self, paper: Paper) -> bool:
        return paper.session_id == self.research_session_id

    def add_paper(self, external_id: str, *, force: bool = False) -> AddPaperResponse:
        """Enqueue ingestion for a paper, or reuse an already indexed one.

        The paper row and its durable ``ingestion_jobs`` row commit together
        before this returns (status ``queued``); the in-process worker does
        the download/extract/embed work afterwards.  ``force`` re-ingests a
        ready paper in place (same paper row, same identity): the old
        document is replaced transactionally only when the new ingestion
        succeeds, and answers tied to the old index are invalidated only
        then.  Re-adding a paper whose job is already active is idempotent:
        the existing job is returned instead of a duplicate.
        """

        cleaned = external_id.strip()
        if not cleaned:
            raise BadRequestError(
                "external_id must not be empty.", code="invalid_external_id"
            )
        normalized_id = normalize_external_id(cleaned)
        if not normalized_id:
            raise BadRequestError(
                "external_id must contain a valid arXiv identifier.",
                code="invalid_external_id",
            )

        # First look without a row lock so arXiv can be queried while no
        # database lock is held.  The row is locked again below, after the
        # network call, and the state is re-checked under that lock.
        paper = self.session.scalar(
            select(Paper).where(
                Paper.source == "arxiv",
                Paper.external_id == normalized_id,
                self._session_condition(),
            )
        )
        reused = self._existing_paper_response(paper, force=force)
        if reused is not None:
            self.session.rollback()
            return reused

        discovered = None
        if paper is None or not paper.pdf_url or not paper.title:
            discovered = self.services.discovery.get_paper(normalized_id)
            if paper is None and discovered is None:
                raise PaperNotFoundError(details={"external_id": normalized_id})

        if paper is None:
            # Re-check after discovery: another request may have inserted
            # this session's copy meanwhile. (With a NULL legacy session the
            # composite unique constraint cannot catch that race, since
            # NULLs compare distinct, so the re-check matters there too.)
            paper = self.session.scalar(
                select(Paper).where(
                    Paper.source == "arxiv",
                    Paper.external_id == normalized_id,
                    self._session_condition(),
                )
            )

        if paper is not None:
            # ``populate_existing`` overwrites the identity-mapped instance with
            # the locked row's current values.  Without it the re-check below
            # would see the stale snapshot taken before the lock was acquired.
            paper = self.session.scalar(
                select(Paper)
                .where(Paper.id == paper.id, self._session_condition())
                .with_for_update()
                .execution_options(populate_existing=True)
            )
            if paper is None:
                raise PaperNotFoundError(details={"external_id": normalized_id})
            # The row may have changed while discovery was running.
            reused = self._existing_paper_response(paper, force=force)
            if reused is not None:
                self.session.rollback()
                return reused
            if discovered is not None:
                self._update_from_discovery(paper, discovered)
        else:
            paper = self._create_paper(discovered)
            self.session.add(paper)
            try:
                self.session.flush()
            except IntegrityError as exc:
                self.session.rollback()
                # Another request won the insert race.  Reuse its result when
                # it already finished instead of reporting a spurious conflict.
                existing = self.session.scalar(
                    select(Paper).where(
                        Paper.source == "arxiv",
                        Paper.external_id == normalized_id,
                        self._session_condition(),
                    )
                )
                reused = self._existing_paper_response(existing, force=force)
                if reused is not None:
                    return reused
                raise PaperProcessingError(
                    details={"external_id": normalized_id, "status": "processing"}
                ) from exc

        return self._enqueue_job(paper, force=force)

    def _existing_paper_response(
        self, paper: Paper | None, *, force: bool = False
    ) -> AddPaperResponse | None:
        """Return the response for a paper that needs no new job, if any.

        Shared by the pre-lock snapshot and the post-lock re-check so both
        enforce the same rules.  An active job makes the submission
        idempotent: the existing job is returned (a forced re-ingest while
        one is active is still a 409).  A ready paper is reused unless its
        index version is stale (422) or ``force`` asks for a rebuild.  A
        ``queued``/``processing``/``failed`` paper with no active job falls
        through so the caller enqueues a fresh job — that is the recovery
        path for interrupted work.
        """

        if paper is None:
            return None
        active = active_job_for_paper(self.session, paper.id)
        if active is not None:
            if force:
                raise PaperProcessingError(
                    details={
                        "paper_id": str(paper.id),
                        "job_id": str(active.id),
                        "status": paper.status,
                        "reason": "ingestion_worker_still_running",
                    }
                )
            return self._build_add_response(
                paper,
                job_id=active.id,
                status="processing" if active.status == "running" else "queued",
            )
        if INGESTION_REGISTRY.is_active(paper.id):
            raise PaperProcessingError(
                details={
                    "paper_id": str(paper.id),
                    "status": "processing",
                    "reason": "ingestion_worker_still_running",
                }
            )
        if paper.status == "ready" and not force:
            if paper.index_version != self.settings.index_version:
                raise IndexVersionMismatchError(
                    details={
                        "paper_id": str(paper.id),
                        "paper_index_version": paper.index_version,
                        "current_index_version": self.settings.index_version,
                    }
                )
            latest = latest_job_for_paper(self.session, paper.id)
            return self._build_add_response(
                paper, reused=True, job_id=latest.id if latest else None
            )
        return None

    # Backwards-compatible alias for the pre-queue name.
    _reuse_or_reject = _existing_paper_response

    def _enqueue_job(self, paper: Paper, *, force: bool = False) -> AddPaperResponse:
        """Persist a queued job for ``paper`` and wake the worker.

        The paper status flip and the job insert commit together; the
        partial unique index on active jobs is the final duplicate guard
        if two submissions race past the checks above.
        """

        job = IngestionJob(
            paper_id=paper.id,
            session_id=paper.session_id,
            kind="ingest",
            status="queued",
            force=force,
            target_index_version=self.settings.index_version,
            attempts=0,
            max_attempts=self.settings.ingestion_max_attempts,
            run_after=bind_now(self.session),
            lease_token=0,
        )
        paper.status = "queued"
        paper.error = None
        paper.processing_started_at = None
        self.session.add(job)
        try:
            self.session.flush()
        except IntegrityError as exc:
            self.session.rollback()
            active = active_job_for_paper(self.session, paper.id)
            if active is not None:
                if force:
                    raise PaperProcessingError(
                        details={
                            "paper_id": str(paper.id),
                            "job_id": str(active.id),
                            "status": "processing",
                            "reason": "ingestion_worker_still_running",
                        }
                    ) from exc
                stored = self.session.get(Paper, paper.id)
                if stored is None:
                    raise PaperNotFoundError(
                        details={"paper_id": str(paper.id)}
                    ) from exc
                return self._build_add_response(
                    stored,
                    job_id=active.id,
                    status=("processing" if active.status == "running" else "queued"),
                )
            raise PaperProcessingError(
                details={
                    "paper_id": str(paper.id),
                    "status": "queued",
                    "reason": "ingestion_job_conflict",
                }
            ) from exc
        self.session.commit()
        logger.info(
            "ingestion job enqueued job_id=%s paper_id=%s force=%s "
            "target_index_version=%s",
            job.id,
            paper.id,
            force,
            job.target_index_version,
        )
        self._dispatch_worker()
        return self._build_add_response(paper, job_id=job.id, status="queued")

    def retry_paper(self, paper_id: uuid.UUID) -> AddPaperResponse:
        """Enqueue a fresh ingestion job for one of this session's papers.

        Idempotent while a job is active (the existing job is returned);
        a ready paper is a 409 — re-adding it with ``force=true`` is the
        rebuild path.  Failed and orphaned (queued/processing with no
        active job) papers are enqueued for another attempt.
        """

        paper = self.session.scalar(
            select(Paper)
            .where(Paper.id == paper_id, self._session_condition())
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if paper is None:
            raise PaperNotFoundError(details={"paper_id": str(paper_id)})
        active = active_job_for_paper(self.session, paper.id)
        if active is not None:
            self.session.rollback()
            return self._build_add_response(
                paper,
                job_id=active.id,
                status="processing" if active.status == "running" else "queued",
            )
        if paper.status == "ready":
            self.session.rollback()
            raise ConflictError(
                "Paper is already processed; use force to re-ingest it.",
                code="paper_already_ready",
                details={"paper_id": str(paper_id)},
            )
        return self._enqueue_job(paper, force=False)

    def get_paper_job(
        self, paper_id: uuid.UUID, job_id: uuid.UUID | None = None
    ) -> IngestionJobInfo:
        """Latest (or addressed) job for a paper owned by this session."""

        paper = self.session.scalar(
            select(Paper).where(Paper.id == paper_id, self._session_condition())
        )
        if paper is None:
            raise PaperNotFoundError(details={"paper_id": str(paper_id)})
        if job_id is not None:
            job = self.session.scalar(
                select(IngestionJob).where(
                    IngestionJob.id == job_id,
                    IngestionJob.paper_id == paper_id,
                )
            )
        else:
            job = latest_job_for_paper(self.session, paper_id)
        if job is None:
            raise NotFoundError(
                "Ingestion job not found.",
                code="ingestion_job_not_found",
                details={"paper_id": str(paper_id), "job_id": str(job_id or "")},
            )
        return job_info(job)

    def get_job(self, job_id: uuid.UUID) -> IngestionJobInfo:
        """One job by id, visible only to the owning session."""

        job = self.session.scalar(
            select(IngestionJob)
            .join(Paper, IngestionJob.paper_id == Paper.id)
            .where(IngestionJob.id == job_id, self._session_condition())
        )
        if job is None:
            raise NotFoundError(
                "Ingestion job not found.",
                code="ingestion_job_not_found",
                details={"job_id": str(job_id)},
            )
        return job_info(job)

    def _create_paper(self, discovered) -> Paper:
        published = discovered.published
        return Paper(
            session_id=self.research_session_id,
            source=discovered.source or "arxiv",
            external_id=discovered.external_id,
            title=discovered.title,
            abstract=discovered.abstract,
            authors=list(discovered.authors),
            published_at=published,
            year=published.year if published else None,
            venue=discovered.venue,
            doi=discovered.doi,
            pdf_url=discovered.pdf_url,
            status="queued",
            index_version=self.settings.index_version,
        )

    def _update_from_discovery(self, paper: Paper, discovered) -> None:
        paper.title = discovered.title or paper.title
        paper.abstract = discovered.abstract or paper.abstract
        paper.authors = list(discovered.authors) or paper.authors
        paper.published_at = discovered.published or paper.published_at
        if discovered.published is not None:
            paper.year = discovered.published.year
        paper.venue = discovered.venue or paper.venue
        paper.doi = discovered.doi or paper.doi
        paper.pdf_url = discovered.pdf_url or paper.pdf_url

    def _validate_result(self, result: IngestionResult) -> None:
        if not result.chunks:
            raise IngestionError(
                "No extractable text found in PDF.",
                code="no_extractable_text",
            )
        if result.embedding_model != MINILM_EMBEDDING_MODEL:
            raise IngestionError(
                "Only all-MiniLM-L6-v2 embeddings are supported.",
                code="embedding_model_mismatch",
                details={
                    "expected": MINILM_EMBEDDING_MODEL,
                    "actual": result.embedding_model,
                },
            )
        if result.embedding_dim != MINILM_EMBEDDING_DIM:
            raise IngestionError(
                "Only 384-dimensional embeddings are supported.",
                code="embedding_dimension_mismatch",
                details={
                    "expected": MINILM_EMBEDDING_DIM,
                    "actual": result.embedding_dim,
                },
            )
        checks = (
            (
                result.index_version,
                self.settings.index_version,
                "index_version_mismatch",
                "index version",
            ),
            (
                result.embedding_model,
                self.settings.embedding_model,
                "embedding_model_mismatch",
                "embedding model",
            ),
            (
                result.embedding_revision,
                self.settings.embedding_revision,
                "embedding_revision_mismatch",
                "embedding revision",
            ),
            (
                result.embedding_dim,
                self.settings.embedding_dim,
                "embedding_dimension_mismatch",
                "embedding dimension",
            ),
            (
                result.embedding_normalized,
                self.settings.embedding_normalized,
                "embedding_normalization_mismatch",
                "embedding normalization",
            ),
            (
                result.chunking_version,
                self.settings.chunking_version,
                "chunking_version_mismatch",
                "chunking version",
            ),
        )
        for actual, expected, code, label in checks:
            if actual != expected:
                raise IngestionError(
                    f"Ingestion {label} does not match the configured value.",
                    code=code,
                    details={"expected": expected, "actual": actual},
                )
        indices = [draft.chunk_index for draft in result.chunks]
        if len(set(indices)) != len(indices):
            raise IngestionError(
                "Ingestion returned duplicate chunk indices.",
                code="duplicate_chunk_index",
            )
        for draft in result.chunks:
            if len(draft.embedding) != result.embedding_dim:
                raise IngestionError(
                    "A chunk embedding has the wrong dimension.",
                    code="embedding_dimension_mismatch",
                )

    def _persist_result(
        self,
        paper: Paper,
        request: IngestionRequest,
        result: IngestionResult,
        *,
        commit: bool = True,
    ) -> None:
        """Replace the paper's document/chunks with the ingestion result.

        With ``commit=False`` the writes are only flushed: the ingestion
        worker fuses this with the fenced job-success update in a single
        transaction so a stale attempt's result can never commit.
        """
        existing = self.session.scalar(
            select(Document)
            .options(selectinload(Document.chunks))
            .where(Document.paper_id == paper.id)
        )
        if existing is not None and self._can_reuse(existing, result):
            document = existing
            self._apply_document(document, result)
            self._sync_chunks(document, result)
        else:
            self._invalidate_stale_answers(paper.id)
            if existing is not None:
                self.session.delete(existing)
                self.session.flush()
            document = self._new_document(paper, request, result)
            self.session.add(document)
            self.session.flush()
            for draft in result.chunks:
                self.session.add(self._new_chunk(document, paper, draft, result))

        paper.status = "ready"
        paper.error = None
        paper.index_version = result.index_version
        paper.processing_started_at = None
        if commit:
            self.session.commit()
        else:
            self.session.flush()

    def _can_reuse(self, document: Document, result: IngestionResult) -> bool:
        if document.status != "extracted":
            return False
        if document.content_hash != result.content_hash:
            return False
        configuration = (
            document.parser_name == (result.parser_name or "unknown"),
            document.parser_version == (result.parser_version or "unknown"),
            document.embedding_model == result.embedding_model,
            document.embedding_revision == result.embedding_revision,
            document.embedding_dim == result.embedding_dim,
            document.embedding_normalized == result.embedding_normalized,
            document.chunking_version == result.chunking_version,
            document.index_version == result.index_version,
        )
        if not all(configuration):
            return False
        chunks = sorted(document.chunks, key=lambda item: item.chunk_index)
        if len(chunks) != len(result.chunks):
            return False
        for chunk, draft in zip(chunks, result.chunks, strict=True):
            if chunk.chunk_index != draft.chunk_index or chunk.text != draft.text:
                return False
        return True

    def _apply_document(
        self,
        document: Document,
        result: IngestionResult,
    ) -> None:
        document.storage_path = result.storage_path
        document.page_count = result.page_count
        document.references_json = result.references
        document.parser_name = result.parser_name or "unknown"
        document.parser_version = result.parser_version or "unknown"
        document.warnings = list(result.warnings)
        document.embedding_model = result.embedding_model
        document.embedding_revision = result.embedding_revision
        document.embedding_dim = result.embedding_dim
        document.embedding_normalized = result.embedding_normalized
        document.chunking_version = result.chunking_version
        document.index_version = result.index_version
        document.status = "extracted"
        document.extracted_at = _now()

    def _sync_chunks(
        self,
        document: Document,
        result: IngestionResult,
    ) -> None:
        chunks = {chunk.chunk_index: chunk for chunk in document.chunks}
        for draft in result.chunks:
            chunk = chunks[draft.chunk_index]
            chunk.section_path = draft.section_path
            chunk.section_level = draft.section_level
            chunk.page_start = draft.page_start
            chunk.page_end = draft.page_end
            chunk.char_start = draft.char_start
            chunk.char_end = draft.char_end
            chunk.token_count = draft.token_count
            chunk.embedding = draft.embedding
            chunk.embedding_model = result.embedding_model
            chunk.embedding_revision = result.embedding_revision
            chunk.embedding_dim = result.embedding_dim
            chunk.embedding_normalized = result.embedding_normalized
            chunk.index_version = result.index_version
            chunk.chunking_version = result.chunking_version
            chunk.quality_flags = draft.quality_flags
            chunk.metadata_json = draft.metadata

    def _new_document(
        self,
        paper: Paper,
        request: IngestionRequest,
        result: IngestionResult,
    ) -> Document:
        return Document(
            id=request.document_id,
            paper_id=paper.id,
            session_id=paper.session_id,
            storage_path=result.storage_path,
            content_hash=result.content_hash,
            page_count=result.page_count,
            references_json=result.references,
            parser_name=result.parser_name or "unknown",
            parser_version=result.parser_version or "unknown",
            warnings=list(result.warnings),
            embedding_model=result.embedding_model,
            embedding_revision=result.embedding_revision,
            embedding_dim=result.embedding_dim,
            embedding_normalized=result.embedding_normalized,
            chunking_version=result.chunking_version,
            index_version=result.index_version,
            status="extracted",
            extracted_at=_now(),
        )

    def _new_chunk(self, document, paper, draft, result) -> Chunk:
        chunk_id = uuid.uuid5(CHUNK_NAMESPACE, f"{document.id}:{draft.chunk_index}")
        return Chunk(
            id=chunk_id,
            document_id=document.id,
            paper_id=paper.id,
            session_id=paper.session_id,
            chunk_index=draft.chunk_index,
            section_path=draft.section_path,
            section_level=draft.section_level,
            page_start=draft.page_start,
            page_end=draft.page_end,
            char_start=draft.char_start,
            char_end=draft.char_end,
            token_count=draft.token_count,
            text=draft.text,
            embedding=draft.embedding,
            embedding_model=result.embedding_model,
            embedding_revision=result.embedding_revision,
            embedding_dim=result.embedding_dim,
            embedding_normalized=result.embedding_normalized,
            index_version=result.index_version,
            chunking_version=result.chunking_version,
            quality_flags=draft.quality_flags,
            metadata_json=draft.metadata,
        )

    def _invalidate_stale_answers(self, paper_id: uuid.UUID) -> None:
        answers = self.session.scalars(
            select(Answer)
            .join(Query, Answer.query_id == Query.id)
            .where(Query.paper_id == paper_id)
        ).all()
        for answer in answers:
            if answer.verification_status not in {"verified", "partial"}:
                continue
            payload = dict(answer.answer_json or {})
            payload["stale"] = True
            payload["stale_reason"] = "paper_reprocessed"
            payload["previous_verification_status"] = answer.verification_status
            answer.answer_json = payload
            answer.verification_status = "failed"

    def _fail(
        self,
        paper: Paper,
        message: str,
        *,
        code: str,
        processing_time_ms: int | None = None,
    ) -> AddPaperResponse:
        self.session.rollback()
        stored = self.session.get(Paper, paper.id)
        if stored is None or not self._is_own(stored):
            raise PaperNotFoundError(details={"paper_id": str(paper.id)})
        stored.status = "failed"
        stored.error = f"{code}: {message}" if code else message
        stored.processing_started_at = None
        self.session.commit()
        return self._build_add_response(stored, processing_time_ms=processing_time_ms)

    def _build_add_response(
        self,
        paper: Paper,
        *,
        processing_time_ms: int | None = None,
        reused: bool | None = None,
        job_id: uuid.UUID | None = None,
        status: str | None = None,
    ) -> AddPaperResponse:
        document = self.session.scalar(
            select(Document).where(Document.paper_id == paper.id)
        )
        chunk_count = self.session.scalar(
            select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id)
        )
        references_count = len(document.references_json or []) if document else 0
        return AddPaperResponse(
            paper_id=paper.id,
            status=status or paper.status,
            job_id=job_id,
            document_id=document.id if document else None,
            chunk_count=int(chunk_count or 0),
            references_count=references_count,
            processing_time_ms=processing_time_ms,
            error=paper.error,
            reused=reused,
        )

    def delete_paper(self, paper_id: uuid.UUID) -> None:
        """Delete one of the current session's papers and all dependent rows.

        Other sessions' copies of the same arXiv paper are distinct rows
        (unique per ``(session_id, source, external_id)``) and are never
        touched. Deletion is rejected with 409 while an ingestion for this
        paper is active (registry) or recently started, so it cannot
        interfere with in-flight work; a stale ``processing`` row left by an
        interrupted worker can still be deleted. Document/chunk/query/
        answer/citation rows cascade from the paper row.
        """

        paper = self.session.scalar(
            select(Paper)
            .where(Paper.id == paper_id, self._session_condition())
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if paper is None:
            raise PaperNotFoundError(details={"paper_id": str(paper_id)})

        active_job = active_job_for_paper(self.session, paper.id)
        if active_job is not None:
            self.session.rollback()
            raise PaperProcessingError(
                details={
                    "paper_id": str(paper_id),
                    "job_id": str(active_job.id),
                    "status": paper.status,
                    "reason": "ingestion_job_active",
                }
            )
        if INGESTION_REGISTRY.is_active(paper_id):
            self.session.rollback()
            raise PaperProcessingError(
                details={
                    "paper_id": str(paper_id),
                    "status": "processing",
                    "reason": "ingestion_worker_still_running",
                }
            )
        if paper.status == "processing":
            started = _as_aware(paper.processing_started_at)
            # Align with cleanup's has_active_ingestion: a processing row
            # with no start timestamp is treated as active, not stale.
            stale = (
                started is not None
                and (_now() - started).total_seconds()
                > self.settings.processing_stale_seconds
            )
            if not stale:
                self.session.rollback()
                raise PaperProcessingError(
                    details={"paper_id": str(paper_id), "status": paper.status}
                )

        document = paper.document
        storage_path = document.storage_path if document is not None else None
        source = paper.source
        external_id = paper.external_id
        self.session.delete(paper)
        self.session.commit()

        # Best-effort removal of the stored PDF. Paths are derived from the
        # external id, so copies of the same paper in other sessions share
        # the file. Unlink only when nothing else can still need it: no
        # other persisted document references the path AND no other paper
        # row for the same source/external id exists in any session. The
        # paper-row check closes the in-flight window — a concurrent
        # ingestion commits its (processing) paper row before downloading,
        # but creates its document only after extraction, so counting
        # documents alone would unlink a file being downloaded/extracted.
        if storage_path:
            try:
                remaining_documents = self.session.scalar(
                    select(func.count(Document.id)).where(
                        Document.storage_path == storage_path
                    )
                )
                remaining_papers = self.session.scalar(
                    select(func.count(Paper.id)).where(
                        Paper.source == source,
                        Paper.external_id == external_id,
                    )
                )
                if not remaining_documents and not remaining_papers:
                    Path(storage_path).unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove stored PDF %s", storage_path)

    def list_papers(self, limit: int, offset: int) -> PaperListResponse:
        papers = (
            self.session.scalars(
                select(Paper)
                .options(selectinload(Paper.document))
                .where(self._session_condition())
                .order_by(Paper.added_at.desc(), Paper.created_at.desc())
                .offset(offset)
                .limit(limit)
            )
            .unique()
            .all()
        )
        items = []
        for paper in papers:
            chunk_count = self.session.scalar(
                select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id)
            )
            references_count = (
                len(paper.document.references_json or []) if paper.document else 0
            )
            items.append(
                PaperSummary(
                    paper_id=paper.id,
                    title=paper.title,
                    status=paper.status,
                    chunk_count=int(chunk_count or 0),
                    references_count=references_count,
                    added_at=paper.added_at,
                )
            )
        return PaperListResponse(items=items)

    def get_paper(self, paper_id: uuid.UUID) -> PaperDetail:
        paper = self.session.scalar(
            select(Paper)
            .options(selectinload(Paper.document))
            .where(Paper.id == paper_id, self._session_condition())
        )
        if paper is None:
            raise PaperNotFoundError(details={"paper_id": str(paper_id)})
        chunk_count = self.session.scalar(
            select(func.count(Chunk.id)).where(Chunk.paper_id == paper.id)
        )
        document = paper.document
        document_info = None
        references: list[Any] = []
        if document is not None:
            references = list(document.references_json or [])
            document_info = DocumentInfo(
                document_id=document.id,
                status=document.status,
                page_count=document.page_count,
                content_hash=document.content_hash,
                parser_name=document.parser_name,
                parser_version=document.parser_version,
                warnings=list(document.warnings or []),
                extracted_at=document.extracted_at,
                error=document.error,
            )
        return PaperDetail(
            paper_id=paper.id,
            external_id=paper.external_id,
            source=paper.source,
            title=paper.title,
            abstract=paper.abstract,
            authors=list(paper.authors or []),
            published_at=paper.published_at,
            year=paper.year,
            venue=paper.venue,
            doi=paper.doi,
            pdf_url=paper.pdf_url,
            status=paper.status,
            error=paper.error,
            index_version=paper.index_version,
            processing_started_at=_as_aware(paper.processing_started_at),
            added_at=_as_aware(paper.added_at),
            updated_at=_as_aware(paper.updated_at),
            document=document_info,
            chunk_count=int(chunk_count or 0),
            references=references,
            job=(
                job_info(latest)
                if (latest := latest_job_for_paper(self.session, paper.id))
                else None
            ),
        )
