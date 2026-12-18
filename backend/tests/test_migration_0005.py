"""PostgreSQL migration tests for 0005_ingestion_jobs.

Gated on ``TRAIL_TEST_DATABASE_URL`` like ``test_migration_0004.py``:
runs Alembic itself, upgrades a 0004 schema seeded with pre-queue rows, and
verifies the queued status, interruption marking, the jobs table with its
partial active-job index, and downgrade behavior.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from alembic.command import upgrade
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError, OperationalError

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; migration tests skipped",
)


_BACKEND_DIR = Path(__file__).resolve().parents[1]
ALEMBIC_INI = _BACKEND_DIR / "alembic.ini"

PROCESSING_PAPER_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")
READY_PAPER_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
SESSION_ID = uuid.UUID("55555555-5555-4555-8555-555555555555")


def _alembic_config() -> Config:
    config = Config(str(ALEMBIC_INI))
    config.set_main_option("sqlalchemy.url", DATABASE_URL.replace("%", "%%"))
    return config


def _seed_paper(connection, paper_id, status):
    connection.execute(
        text(
            """
            INSERT INTO papers (
                id, session_id, source, external_id, title, authors,
                status, pdf_url, index_version, processing_started_at
            ) VALUES (
                :id, :session_id, 'arxiv', :external_id, :title,
                '[]'::jsonb, :status, 'https://arxiv.org/pdf/x', 'idx', now()
            )
            """
        ),
        {
            "id": str(paper_id),
            "session_id": str(SESSION_ID),
            "external_id": f"2401.{paper_id.int % 100000:05d}",
            "title": "Seeded",
            "status": status,
        },
    )


def _seed_job(connection, paper_id, job_status="queued", attempts=0):
    connection.execute(
        text(
            """
            INSERT INTO ingestion_jobs (
                id, paper_id, kind, status, force, target_index_version,
                priority, attempts, max_attempts, lease_token, lease_expires_at
            ) VALUES (
                gen_random_uuid(), :paper_id, 'ingest', :job_status, false, 'idx',
                0, :attempts, 3, 0,
                CASE WHEN :is_running THEN now() + interval '5 minutes' END
            )
            """
        ),
        {
            "paper_id": str(paper_id),
            "job_status": job_status,
            "attempts": attempts,
            "is_running": job_status == "running",
        },
    )


def _seed_session(connection):
    connection.execute(
        text("INSERT INTO research_sessions (id, token_hash) VALUES (:id, :h)"),
        {"id": str(SESSION_ID), "h": uuid.uuid4().hex * 2},
    )


def _upgrade_to(head_config: Config, target: str):
    upgrade(head_config, target)


def _downgrade_to(head_config: Config, target: str):
    upgrade(head_config, "head")
    # Actually use downgrade
    from alembic import command

    command.downgrade(head_config, target)


@pytest.fixture
def engine():
    """Create a fresh PostgreSQL engine for each test."""
    engine = create_engine(DATABASE_URL)
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            from app.db import Base

            Base.metadata.drop_all(connection)
            connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    except OperationalError as exc:
        engine.dispose()
        pytest.skip(f"PostgreSQL is not reachable: {exc}")
    except Exception as exc:  # noqa: BLE001
        engine.dispose()
        pytest.skip(f"pgvector extension is unavailable: {exc}")
    yield engine
    engine.dispose()


@pytest.fixture
def config(engine):
    return _alembic_config()


@pytest.fixture
def engine_with_schema(engine, config):
    """Set up the schema by upgrading to 0004_session_ownership."""
    upgrade(config, "0004_session_ownership")
    with engine.begin() as connection:
        _seed_session(connection)
    return engine


def test_upgrade_0004_to_0005_marks_processing_failed_and_creates_jobs(engine, config):
    """Upgrade from 0004 to 0005: processing papers become failed, queued gets index."""
    upgrade(config, "0004_session_ownership")
    with engine.begin() as connection:
        _seed_session(connection)
        _seed_paper(connection, PROCESSING_PAPER_ID, "processing")
        _seed_paper(connection, READY_PAPER_ID, "ready")

    upgrade(config, "head")

    with engine.begin() as connection:
        status = connection.execute(
            text("SELECT status FROM papers WHERE id = :id"),
            {"id": str(PROCESSING_PAPER_ID)},
        ).scalar()
        assert status == "failed"
        error = connection.execute(
            text("SELECT error FROM papers WHERE id = :id"),
            {"id": str(PROCESSING_PAPER_ID)},
        ).scalar()
        assert error.startswith("interrupted_by_upgrade:")
        ready_status = connection.execute(
            text("SELECT status FROM papers WHERE id = :id"),
            {"id": str(READY_PAPER_ID)},
        ).scalar()
        assert ready_status == "ready"
        version = connection.execute(
            text("SELECT version_num FROM alembic_version"),
        ).scalar()
        assert version == "0006_chunks_embedding_hnsw"
        index_rows = connection.execute(
            text("SELECT indexname FROM pg_indexes WHERE tablename = 'ingestion_jobs'")
        ).fetchall()
        index_names = {row[0] for row in index_rows}
        assert "uq_ingestion_jobs_active_paper" in index_names
        assert "ix_ingestion_jobs_claim" in index_names
        chunk_indexes = (
            connection.execute(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE indexname = 'ix_chunks_embedding_hnsw'"
                )
            )
            .scalars()
            .all()
        )
        assert len(chunk_indexes) == 1
        assert "USING hnsw (embedding vector_cosine_ops)" in chunk_indexes[0]


def test_hnsw_migration_downgrade_and_upgrade(engine, config):
    """The new index is removed and recreated across an Alembic round trip."""
    upgrade(config, "head")
    with engine.begin() as connection:
        assert (
            connection.execute(
                text("SELECT to_regclass('ix_chunks_embedding_hnsw')")
            ).scalar()
            == "ix_chunks_embedding_hnsw"
        )

    from alembic import command

    command.downgrade(config, "0005_ingestion_jobs")
    with engine.begin() as connection:
        assert (
            connection.execute(
                text("SELECT to_regclass('ix_chunks_embedding_hnsw')")
            ).scalar()
            is None
        )

    upgrade(config, "head")
    with engine.begin() as connection:
        definition = connection.execute(
            text(
                "SELECT indexdef FROM pg_indexes "
                "WHERE indexname = 'ix_chunks_embedding_hnsw'"
            )
        ).scalar_one()
        assert "vector_cosine_ops" in definition


def test_active_job_uniqueness_and_queued_status(engine, config):
    """Active jobs are unique per paper; queued status is allowed alongside."""
    upgrade(config, "head")
    with engine.begin() as connection:
        _seed_session(connection)
        _seed_paper(connection, READY_PAPER_ID, "queued")
        _seed_job(connection, READY_PAPER_ID, "queued")
    # A second active job for the same paper violates the partial index.
    try:
        with engine.begin() as connection:
            _seed_job(connection, READY_PAPER_ID, "running")
        raise AssertionError("Expected IntegrityError")
    except IntegrityError:
        pass
    # Terminal history is allowed alongside the active job.
    with engine.begin() as connection:
        _seed_job(connection, READY_PAPER_ID, "succeeded")


def test_downgrade_0005_to_0004_converts_queued_and_drops_jobs(engine, config):
    """Downgrade from 0005 to 0004: queued papers become failed, jobs table dropped."""
    upgrade(config, "head")
    with engine.begin() as connection:
        _seed_session(connection)
        _seed_paper(connection, READY_PAPER_ID, "queued")

    command_downgrade = __import__("alembic.command", fromlist=["downgrade"])
    command_downgrade.downgrade(config, "0004_session_ownership")

    with engine.begin() as connection:
        status = connection.execute(
            text("SELECT status FROM papers WHERE id = :id"),
            {"id": str(READY_PAPER_ID)},
        ).scalar()
        assert status == "failed"
        table = connection.execute(
            text("""SELECT count(*) FROM information_schema.tables
            WHERE table_name = 'ingestion_jobs'"""),
        ).scalar()
        assert table == 0
        # The legacy check (without queued) is back in force.
        try:
            with connection.begin_nested():
                _seed_paper(connection, PROCESSING_PAPER_ID, "queued")
            raise AssertionError("Expected IntegrityError")
        except IntegrityError:
            pass
