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
    return Settings(
        database_url="sqlite://",
        data_dir=str(tmp_path),
        rag_services_factory="",
        arxiv_base_url="http://arxiv.test/api/query",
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
    assert response.status_code == 200, response.text
    data = response.json()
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
