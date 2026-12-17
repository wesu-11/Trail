from __future__ import annotations

import signal
import sys
import threading
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from app.interfaces import AppServices, IngestionError, IngestionRequest
from app.main import create_app
from app.models import Paper
from app.providers import unavailable_rag_services
from app.services.library_service import (
    INGESTION_REGISTRY,
    IngestionDeadlineExceeded,
    IngestionWorkerCrashed,
    _release_when_stopped,
    _run_with_deadline,
    _stop_worker,
    _worker_context,
)
from tests.fakes import FakeIngestion


def test_timeout_error_retries_then_fails_and_allows_retry(
    client, bundle, settings, db_session
):
    # The real pipeline raises ingestion_timeout at its deadline checks;
    # the worker treats it as retryable and exhausts the attempt budget
    # before the paper settles as failed.
    from tests.conftest import wait_for_paper

    bundle.ingestion.error = IngestionError(
        "Ingestion deadline exceeded.", code="ingestion_timeout", retryable=True
    )

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 202, response.text
    paper_id = response.json()["paper_id"]

    settled = wait_for_paper(client, paper_id)
    assert settled["status"] == "failed"
    assert settled["error"].startswith("ingestion_timeout:")
    assert settled["job"]["attempts"] == settings.ingestion_max_attempts
    assert settled["job"]["status"] == "failed"
    assert len(bundle.ingestion.calls) == settings.ingestion_max_attempts

    db_session.expire_all()
    stored = db_session.get(Paper, uuid.UUID(paper_id))
    assert stored.status == "failed"

    bundle.ingestion.error = None
    retried = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert retried.status_code == 202
    assert wait_for_paper(client, paper_id)["status"] == "ready"
    assert len(bundle.ingestion.calls) == settings.ingestion_max_attempts + 1


def test_shutdown_requests_cooperative_cancellation_and_requeues(
    app, client, bundle, settings, db_session
):
    # Worker shutdown sets the job cancel event; a cooperative pipeline
    # aborts and the lease is requeued (not failed), ready for restart.
    from tests.conftest import wait_for_paper

    bundle.ingestion.delay = 30
    bundle.ingestion.honor_cancel = True

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 202, response.text
    paper_id = response.json()["paper_id"]
    assert bundle.ingestion.started.wait(10)

    app.state.ingestion_worker.stop(grace_seconds=5)
    assert bundle.ingestion.finished.wait(5)

    db_session.expire_all()
    stored = db_session.get(Paper, uuid.UUID(paper_id))
    assert stored.status == "queued"
    job = client.get(f"/api/v1/library/papers/{paper_id}/job").json()
    assert job["status"] == "queued"
    assert job["attempts"] == 1

    # A restarted worker completes the requeued job.
    bundle.ingestion.delay = 0
    app.state.ingestion_worker.start()
    assert wait_for_paper(client, paper_id)["status"] == "ready"


def test_worker_context_prefers_forkserver_on_linux():
    method = _worker_context().get_start_method()
    expected = "forkserver" if sys.platform.startswith("linux") else "spawn"
    assert method == expected


def test_registry_allows_only_one_ingestion_at_a_time():
    # Global exclusivity: a second worker child would load a second copy of
    # the embedding model and exceed the ~1 GB host budget alongside the
    # parent copy, so any concurrent begin is rejected.
    first, second = uuid.uuid4(), uuid.uuid4()
    assert INGESTION_REGISTRY.try_begin(first)
    assert not INGESTION_REGISTRY.try_begin(second)
    assert not INGESTION_REGISTRY.try_begin(first)
    INGESTION_REGISTRY.end(first)
    assert INGESTION_REGISTRY.try_begin(second)
    INGESTION_REGISTRY.end(second)


def test_second_paper_queues_while_first_is_processing(app, client, bundle, settings):
    # With a durable queue the second paper is accepted (202 queued)
    # instead of rejected; single-concurrency processing orders them.
    from tests.conftest import wait_for_paper
    from tests.fakes import sample_paper

    bundle.discovery.papers.append(sample_paper("2401.00002"))
    bundle.ingestion.delay = 1.5

    first = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert first.status_code == 202, first.text
    assert bundle.ingestion.started.wait(10)

    second = client.post("/api/v1/library/papers", json={"external_id": "2401.00002"})
    assert second.status_code == 202, second.text
    assert second.json()["status"] == "queued"
    assert second.json()["job_id"] != first.json()["job_id"]

    assert wait_for_paper(client, first.json()["paper_id"])["status"] == "ready"
    assert wait_for_paper(client, second.json()["paper_id"])["status"] == "ready"
    assert len(bundle.ingestion.calls) == 2


def test_registry_is_held_until_worker_process_exits():
    process = _worker_context().Process(target=time.sleep, args=(0.2,), daemon=True)
    process.start()
    finished = threading.Event()

    _release_when_stopped(process, finished.set)

    assert not finished.wait(0.05)
    assert finished.wait(2)


def test_stop_worker_terminates_and_joins_before_returning():
    context = _worker_context()
    _, cancel_sender = context.Pipe(duplex=True)
    process = context.Process(target=time.sleep, args=(30,), daemon=True)
    process.start()

    _stop_worker(
        process,
        cancel_sender,
        cancel_grace=0.1,
        kill_grace=1,
    )

    assert not process.is_alive()
    process.join(1)
    process.close()
    cancel_sender.close()


def _worker_request(tmp_path) -> IngestionRequest:
    return IngestionRequest(
        paper_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        external_id="2401.00001",
        pdf_url="https://arxiv.org/pdf/2401.00001",
        title="Example Paper",
        authors=[],
        data_dir=str(tmp_path),
        deadline_seconds=10.0,
    )


def _run_worker(fn, tmp_path, *, deadline: float = 10.0):
    finished = threading.Event()
    try:
        return _run_with_deadline(
            fn,
            _worker_request(tmp_path),
            deadline,
            cancel_grace_seconds=0.2,
            kill_grace_seconds=1,
            on_finished=finished.set,
        )
    finally:
        assert finished.wait(5)


def test_worker_preserves_ingestion_error_contract(tmp_path, mp_manager):
    ingestion = FakeIngestion(manager=mp_manager)
    ingestion.error = IngestionError(
        "input too long",
        code="embedding_input_too_long",
        retryable=True,
        details={"tokens": 258},
    )

    with pytest.raises(IngestionError) as excinfo:
        _run_worker(ingestion.process, tmp_path)

    assert excinfo.value.code == "embedding_input_too_long"
    assert excinfo.value.retryable is True
    assert excinfo.value.details["tokens"] == 258
    assert excinfo.value.details["worker_exception_type"] == "IngestionError"
    assert "Traceback" in excinfo.value.details["worker_traceback"]


def test_worker_preserves_unpicklable_exception_message_and_traceback(
    tmp_path, mp_manager
):
    ingestion = FakeIngestion(manager=mp_manager)
    ingestion.error = RuntimeError("child exploded")
    ingestion.unpicklable_error = True

    with pytest.raises(IngestionWorkerCrashed) as excinfo:
        _run_worker(ingestion.process, tmp_path)

    # The old protocol turned this into a bare EOFError.
    assert "child exploded" in str(excinfo.value)
    assert excinfo.value.details["worker_exception_type"] == "RuntimeError"
    assert "Traceback" in excinfo.value.details["worker_traceback"]


def test_worker_reports_exit_code_when_child_hard_exits(tmp_path, mp_manager):
    ingestion = FakeIngestion(manager=mp_manager)
    ingestion.exit_code = 7

    with pytest.raises(IngestionWorkerCrashed) as excinfo:
        _run_worker(ingestion.process, tmp_path)

    assert excinfo.value.details["worker_exit_code"] == 7
    assert "exit code 7" in str(excinfo.value)


def test_worker_killed_by_signal_reports_signal_and_releases_registry(
    tmp_path, mp_manager
):
    ingestion = FakeIngestion(manager=mp_manager)
    ingestion.kill_signal = signal.SIGKILL

    with pytest.raises(IngestionWorkerCrashed) as excinfo:
        _run_worker(ingestion.process, tmp_path)

    details = excinfo.value.details
    assert details["stage"] == "receive"
    assert details["cause"] == "EOFError"
    assert details["worker_exit_code"] == -signal.SIGKILL
    assert details["worker_terminated_by_signal"] is True
    assert details["worker_signal"] == "SIGKILL"
    assert "SIGKILL" in str(excinfo.value)


def test_worker_reports_unserializable_result(tmp_path, mp_manager):
    ingestion = FakeIngestion(manager=mp_manager)
    ingestion.unpicklable_result = True

    with pytest.raises(IngestionWorkerCrashed) as excinfo:
        _run_worker(ingestion.process, tmp_path)

    assert excinfo.value.details["stage"] == "send"
    assert "could not send" in str(excinfo.value)


def test_worker_timeout_reports_deadline_and_cleans_up(tmp_path, mp_manager):
    ingestion = FakeIngestion(manager=mp_manager)
    ingestion.delay = 30
    ingestion.honor_cancel = False

    with pytest.raises(IngestionDeadlineExceeded) as excinfo:
        _run_worker(ingestion.process, tmp_path, deadline=0.5)

    assert excinfo.value.deadline_seconds == 0.5
    assert excinfo.value.elapsed_seconds >= 0.5


def test_worker_crash_exception_sanitized_after_retries(
    client, bundle, db_session, settings
):
    # In-process replacement for the old hard-exit/signal subprocess tests
    # (a real os._exit/SIGKILL would now kill the API process itself; the
    # subprocess helper keeps its own direct tests above).  A crash-shaped
    # failure is retryable, sanitized, and exhausts attempts -> failed.
    from tests.conftest import wait_for_paper

    bundle.ingestion.error = IngestionWorkerCrashed(
        "worker exploded",
        details={"stage": "receive", "cause": "EOFError", "worker_exit_code": 7},
    )

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 202, response.text
    settled = wait_for_paper(client, response.json()["paper_id"])
    assert settled["status"] == "failed"
    assert settled["error"].startswith("internal_error:")
    assert "worker exploded" not in settled["error"]
    assert settled["job"]["attempts"] == settings.ingestion_max_attempts

    db_session.expire_all()
    paper = db_session.query(Paper).one()
    assert paper.status == "failed"
    assert not INGESTION_REGISTRY.is_active(paper.id)

    bundle.ingestion.error = None
    retried = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert retried.status_code == 202, retried.text
    assert wait_for_paper(client, paper.id)["status"] == "ready"


def test_unexpected_ingestion_error_sanitized(client, bundle, db_session):
    from tests.conftest import wait_for_paper

    bundle.ingestion.error = RuntimeError("boom")
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 202
    settled = wait_for_paper(client, response.json()["paper_id"])
    assert settled["status"] == "failed"
    assert settled["error"].startswith("internal_error:")
    assert "boom" not in settled["error"]

    db_session.expire_all()
    paper = db_session.query(Paper).one()
    assert paper.status == "failed"
    assert paper.error.startswith("internal_error:")


def test_pipeline_timeout_code_marks_job_failed(client, bundle):
    from tests.conftest import wait_for_paper

    bundle.ingestion.error = IngestionError(
        "embedding service timed out", code="embedding_timeout"
    )
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 202
    settled = wait_for_paper(client, response.json()["paper_id"])
    assert settled["status"] == "failed"
    assert settled["job"]["last_error_code"] == "embedding_timeout"
    assert settled["error"].startswith("embedding_timeout:")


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
        assert response.status_code == 202, response.text
        from tests.conftest import wait_for_paper

        settled = wait_for_paper(client, response.json()["paper_id"])
        assert settled["status"] == "failed"
        assert settled["error"].startswith("service_unavailable:")

    session = factory()
    try:
        paper = session.query(Paper).one()
        assert paper.status == "failed"
        assert paper.error.startswith("service_unavailable:")
    finally:
        session.close()
