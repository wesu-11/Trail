from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

os.environ["ENVIRONMENT"] = "test"
os.environ["ALLOW_SQLITE"] = "true"

import app.models  # noqa: F401
from app.config import Settings, get_settings
from app.db import Base, create_engine_and_session_factory
from app.main import create_app
from app.models import Chunk
from app.services.library_service import INGESTION_REGISTRY, _worker_context
from tests.fakes import FakeBundle


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings(tmp_path) -> Settings:
    # File-backed SQLite (not the shared-connection :memory: pool): the
    # ingestion worker runs on its own thread, and a single shared DBAPI
    # connection interleaves request/worker transactions unreliably.  A
    # per-test file also gives each pooled connection its own SQLite
    # connection, like PostgreSQL.
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'trail-test.db'}",
        data_dir=str(tmp_path),
        rag_services_factory="",
        arxiv_base_url="http://arxiv.test/api/query",
        # Fast queue turnaround for tests; production defaults stay sane.
        ingestion_poll_interval_seconds=0.02,
        ingestion_retry_backoff_seconds=0.01,
        ingestion_retry_max_backoff_seconds=0.05,
        ingestion_reaper_interval_seconds=0.1,
        ingestion_shutdown_grace_seconds=1.0,
    )


@pytest.fixture(scope="session")
def mp_manager():
    with _worker_context().Manager() as manager:
        yield manager


@pytest.fixture(autouse=True)
def reset_ingestion_registry():
    INGESTION_REGISTRY.clear()
    yield
    INGESTION_REGISTRY.clear()
    # Workers are process-wide per engine; stop any lazy-started ones so
    # polling threads from a finished test cannot touch its (dropped) DB.
    from app.services.ingestion_worker import stop_all_workers

    stop_all_workers(grace_seconds=0.2)


def wait_for_paper(client, paper_id, timeout: float = 15.0) -> dict:
    """Poll paper detail until its ingestion settles; return the detail."""

    import time

    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/library/papers/{paper_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in ("ready", "failed"):
            return last
        time.sleep(0.02)
    raise AssertionError(f"paper {paper_id} did not settle: {last.get('status')}")


def add_and_wait(client, external_id: str = "2401.00001", **kwargs) -> dict:
    """POST a paper (202) and poll until ready/failed; detail-shaped dict."""

    payload = {"external_id": external_id}
    payload.update(kwargs)
    response = client.post("/api/v1/library/papers", json=payload)
    assert response.status_code in (200, 202), response.text
    body = response.json()
    if body["status"] in ("ready", "failed") and response.status_code == 200:
        return body
    detail = wait_for_paper(client, body["paper_id"])
    detail.setdefault("job_id", body.get("job_id"))
    return detail


@pytest.fixture
def bundle(settings, mp_manager) -> FakeBundle:
    return FakeBundle(settings, mp_manager)


@pytest.fixture(scope="session")
def pg_engine():
    """Disposable PostgreSQL engine, or skip when none is configured."""

    url = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()
    if not url:
        pytest.skip("TRAIL_TEST_DATABASE_URL is not set")
    engine, _ = create_engine_and_session_factory(url)
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    except OperationalError as exc:  # pragma: no cover - environment dependent
        engine.dispose()
        pytest.skip(f"PostgreSQL is not reachable: {exc}")
    except Exception as exc:  # noqa: BLE001 - missing extension/permission
        engine.dispose()
        pytest.skip(f"pgvector extension is unavailable: {exc}")
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def pg_factory(pg_engine):
    """Fresh schema and session factory for one PostgreSQL test."""

    Base.metadata.drop_all(pg_engine)
    Base.metadata.create_all(pg_engine)
    return sessionmaker(bind=pg_engine, autoflush=False, expire_on_commit=False)


@pytest.fixture
def db(settings):
    engine, factory = create_engine_and_session_factory(settings.database_url)
    Base.metadata.create_all(engine)
    yield engine, factory
    Base.metadata.drop_all(engine)
    engine.dispose()


@pytest.fixture
def app(settings, bundle, db):
    engine, factory = db
    application = create_app(
        settings=settings,
        services=bundle.app_services(),
        session_factory=factory,
    )
    application.state.engine = engine
    return application


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def db_session(db):
    _, factory = db
    session = factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def ready_paper(client, bundle, db_session):
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code in (200, 202), response.text
    posted = response.json()
    detail = wait_for_paper(client, posted["paper_id"])
    assert detail["status"] == "ready", detail
    data = {
        "paper_id": detail["paper_id"],
        "status": detail["status"],
        "document_id": (detail.get("document") or {}).get("document_id"),
        "chunk_count": detail.get("chunk_count", 0),
        "job_id": posted.get("job_id"),
    }
    paper_id = uuid.UUID(data["paper_id"])
    chunk = db_session.scalar(
        select(Chunk)
        .where(Chunk.paper_id == paper_id)
        .order_by(Chunk.chunk_index)
        .limit(1)
    )
    assert chunk is not None
    bundle.retriever.chunk_id = chunk.id
    bundle.retriever.text = chunk.text
    bundle.generator.output = {
        "answer": "The model used a dropout rate of 0.5.",
        "claims": [
            {
                "text": "The model used a dropout rate of 0.5.",
                "chunk_id": str(chunk.id),
                "quote": "dropout rate of 0.5",
            }
        ],
        "insufficient_evidence": False,
        "reason": None,
    }
    return data
