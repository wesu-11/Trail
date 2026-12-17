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


def test_timeout_terminates_uncooperative_worker_and_allows_retry(
    client, bundle, settings, db_session
):
    settings.ingestion_deadline_seconds = 1.0
    bundle.ingestion.delay = 30
    bundle.ingestion.honor_cancel = False

    started = time.monotonic()
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    elapsed = time.monotonic() - started
    assert response.status_code == 504, response.text
    assert elapsed < 5
    error = response.json()["error"]
    assert error["code"] == "ingestion_timeout"
    paper_id = uuid.UUID(error["details"]["paper_id"])

    db_session.expire_all()
    stored = db_session.get(Paper, paper_id)
    assert stored.status == "failed"
    assert stored.error.startswith("ingestion_timeout:")
    assert not INGESTION_REGISTRY.is_active(paper_id)

    bundle.ingestion.delay = 0
    retried = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert retried.status_code == 200
    assert retried.json()["status"] == "ready"
    assert len(bundle.ingestion.calls) == 2


def test_timeout_requests_cooperative_cancellation(
    client, bundle, settings, db_session
):
    settings.ingestion_deadline_seconds = 1.0
    settings.ingestion_cancel_grace_seconds = 2.0
    bundle.ingestion.delay = 30

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 504, response.text
    paper_id = uuid.UUID(response.json()["error"]["details"]["paper_id"])

    assert bundle.ingestion.finished.wait(2)
    assert not INGESTION_REGISTRY.is_active(paper_id)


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


def test_second_paper_ingestion_rejected_while_worker_runs(
    app, client, bundle, settings
):
    from tests.fakes import sample_paper

    bundle.discovery.papers.append(sample_paper("2401.00002"))
    settings.ingestion_deadline_seconds = 1.5
    bundle.ingestion.delay = 30

    outcome: dict = {}

    def ingest_first() -> None:
        outcome["response"] = client.post(
            "/api/v1/library/papers", json={"external_id": "2401.00001"}
        )

    worker = threading.Thread(target=ingest_first, daemon=True)
    worker.start()
    try:
        assert bundle.ingestion.started.wait(10)
        rejected = TestClient(app).post(
            "/api/v1/library/papers", json={"external_id": "2401.00002"}
        )
        assert rejected.status_code == 409, rejected.text
        assert (
            rejected.json()["error"]["details"]["reason"]
            == "ingestion_worker_still_running"
        )
    finally:
        bundle.ingestion.delay = 0
        worker.join(timeout=15)
    assert outcome["response"].status_code == 504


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


def test_worker_hard_exit_returns_500_with_exit_code(client, bundle, db_session):
    bundle.ingestion.exit_code = 7

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})

    assert response.status_code == 500, response.text
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert error["details"]["worker_exit_code"] == 7
    paper = db_session.query(Paper).one()
    assert paper.status == "failed"


def test_worker_killed_by_signal_returns_500_and_allows_retry(
    client, bundle, db_session
):
    bundle.ingestion.kill_signal = signal.SIGKILL

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})

    assert response.status_code == 500, response.text
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert error["details"]["worker_signal"] == "SIGKILL"
    assert error["details"]["worker_exit_code"] == -signal.SIGKILL
    assert error["details"]["worker_terminated_by_signal"] is True
    paper = db_session.query(Paper).one()
    assert paper.status == "failed"
    assert not INGESTION_REGISTRY.is_active(paper.id)

    # The registry entry was released with the dead worker: retry succeeds.
    bundle.ingestion.kill_signal = None
    retried = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert retried.status_code == 200, retried.text
    assert retried.json()["status"] == "ready"


def test_unpicklable_worker_exception_returns_500_with_type(client, bundle):
    bundle.ingestion.error = RuntimeError("child exploded")
    bundle.ingestion.unpicklable_error = True

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})

    assert response.status_code == 500, response.text
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert error["details"]["worker_exception_type"] == "RuntimeError"


def test_unexpected_ingestion_error_returns_500(client, bundle, db_session):
    bundle.ingestion.error = RuntimeError("boom")
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"

    paper = db_session.query(Paper).one()
    assert paper.status == "failed"
    assert paper.error.startswith("internal_error:")


def test_pipeline_timeout_code_returns_504(client, bundle):
    bundle.ingestion.error = IngestionError(
        "embedding service timed out", code="embedding_timeout"
    )
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "embedding_timeout"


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
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"

    session = factory()
    try:
        paper = session.query(Paper).one()
        assert paper.status == "failed"
        assert paper.error.startswith("service_unavailable:")
    finally:
        session.close()
