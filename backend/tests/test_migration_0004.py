"""PostgreSQL migration tests for 0004_session_ownership.

Gated on ``TRAIL_TEST_DATABASE_URL`` pointing at a *disposable* database
(the ``vector`` extension is created if possible), following the pattern of
``test_postgres_concurrency.py``. These tests run Alembic itself — never
``Base.metadata.create_all`` — upgrade a legacy (0003) schema seeded with
pre-session rows to 0004, and verify ownership columns, per-session
uniqueness, FK cascades, legacy invisibility semantics (NULL session), and
downgrade behavior. They must never be pointed at production.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from alembic import command
from app.config import get_settings
from app.db import Base

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; migration tests skipped",
)

_BACKEND_DIR = Path(__file__).resolve().parents[1]
ALEMBIC_INI = _BACKEND_DIR / "alembic.ini"

LEGACY_PAPER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
LEGACY_DOCUMENT_ID = uuid.UUID("22222222-2222-4222-8222-222222222222")


@pytest.fixture
def migrated_engine(monkeypatch):
    get_settings.cache_clear()
    monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
    engine = create_engine(DATABASE_URL)
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            Base.metadata.drop_all(connection)
            connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    except OperationalError as exc:  # pragma: no cover - environment dependent
        engine.dispose()
        pytest.skip(f"PostgreSQL is not reachable: {exc}")
    except Exception as exc:  # noqa: BLE001 - missing extension/permission
        engine.dispose()
        pytest.skip(f"pgvector extension is unavailable: {exc}")
    yield engine
    with engine.begin() as connection:
        Base.metadata.drop_all(connection)
        connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    engine.dispose()
    get_settings.cache_clear()


def _alembic() -> Config:
    config = Config(str(ALEMBIC_INI))
    config.set_main_option("sqlalchemy.url", DATABASE_URL.replace("%", "%%"))
    return config


def _seed_legacy_rows(engine) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO papers (
                    id, source, external_id, title, abstract, authors,
                    status, pdf_url, index_version
                ) VALUES (
                    :id, 'arxiv', '2401.00001', 'Legacy Paper', 'Abstract',
                    '[]'::jsonb, 'ready', 'https://arxiv.org/pdf/2401.00001',
                    'legacy-index'
                )
                """
            ),
            {"id": str(LEGACY_PAPER_ID)},
        )
        connection.execute(
            text(
                """
                INSERT INTO documents (
                    id, paper_id, storage_path, content_hash, status,
                    parser_name, parser_version, warnings, embedding_model,
                    embedding_revision, embedding_dim, embedding_normalized,
                    chunking_version, index_version
                ) VALUES (
                    :id, :paper_id, :path, :hash, 'extracted', 'test', '1',
                    '[]'::jsonb, 'all-MiniLM-L6-v2', 'rev', 384, true, 'v2',
                    'legacy-index'
                )
                """
            ),
            {
                "id": str(LEGACY_DOCUMENT_ID),
                "paper_id": str(LEGACY_PAPER_ID),
                "path": "/tmp/legacy.pdf",
                "hash": "a" * 64,
            },
        )


def _scalar(engine, sql: str):
    with engine.connect() as connection:
        return connection.execute(text(sql)).scalar()


def _seed_session_copy(engine, external_id="2401.00001", title="Session Copy"):
    session_id = uuid.uuid4()
    paper_id = uuid.uuid4()
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO research_sessions (id, token_hash)
                VALUES (:id, :hash)
                """
            ),
            {"id": str(session_id), "hash": uuid.uuid4().hex * 2},
        )
        connection.execute(
            text(
                """
                INSERT INTO papers (
                    id, session_id, source, external_id, title, authors,
                    status, pdf_url, index_version
                ) VALUES (
                    :id, :session_id, 'arxiv', :external_id, :title,
                    '[]'::jsonb, 'ready', 'https://arxiv.org/pdf/x', 'idx'
                )
                """
            ),
            {
                "id": str(paper_id),
                "session_id": str(session_id),
                "external_id": external_id,
                "title": title,
            },
        )
    return session_id, paper_id


def test_upgrade_0003_to_0004_preserves_legacy_rows_as_null_session(migrated_engine):
    command.upgrade(_alembic(), "0003_schema_consistency")
    _seed_legacy_rows(migrated_engine)

    command.upgrade(_alembic(), "head")

    # Legacy rows survive the migration with NULL session ownership: the API
    # never matches NULL-session papers, so they stay invisible to every new
    # session instead of being exposed to all of them.
    assert (
        _scalar(
            migrated_engine,
            f"SELECT session_id FROM papers WHERE id = '{LEGACY_PAPER_ID}'",
        )
        is None
    )
    assert (
        _scalar(
            migrated_engine,
            f"SELECT session_id FROM documents WHERE id = '{LEGACY_DOCUMENT_ID}'",
        )
        is None
    )
    assert _scalar(migrated_engine, "SELECT count(*) FROM research_sessions") == 0


def test_per_session_uniqueness_and_fk_cascade_after_upgrade(migrated_engine):
    command.upgrade(_alembic(), "head")

    session_a, paper_a = _seed_session_copy(migrated_engine)
    # Same external paper in a different session: allowed, distinct copy.
    session_b, paper_b = _seed_session_copy(migrated_engine)
    assert paper_a != paper_b

    # Duplicate within one session: rejected by the composite unique key.
    with pytest.raises(Exception):  # noqa: B017 - DBAPI integrity error type
        _insert_duplicate(migrated_engine, session_a)

    # Deleting a session cascades (DB-level FK) to its papers only.
    with migrated_engine.begin() as connection:
        connection.execute(
            text("DELETE FROM research_sessions WHERE id = :id"),
            {"id": str(session_a)},
        )
    assert (
        _scalar(migrated_engine, f"SELECT count(*) FROM papers WHERE id = '{paper_a}'")
        == 0
    )
    assert (
        _scalar(migrated_engine, f"SELECT count(*) FROM papers WHERE id = '{paper_b}'")
        == 1
    )


def _insert_duplicate(engine, session_id) -> None:
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO papers (
                    id, session_id, source, external_id, title, authors,
                    status, pdf_url, index_version
                ) VALUES (
                    :id, :session_id, 'arxiv', '2401.00001', 'Duplicate',
                    '[]'::jsonb, 'ready', 'https://arxiv.org/pdf/x', 'idx'
                )
                """
            ),
            {"id": str(uuid.uuid4()), "session_id": str(session_id)},
        )


def test_downgrade_fails_with_per_session_duplicates_then_succeeds(migrated_engine):
    command.upgrade(_alembic(), "head")
    _seed_session_copy(migrated_engine)
    _seed_session_copy(migrated_engine)

    # Restoring global (source, external_id) uniqueness cannot succeed while
    # two sessions own copies of the same paper; the transactional DDL must
    # leave the schema at 0005: its downgrade succeeds, then the older 0004
    # ownership downgrade fails on the duplicated paper rows.
    with pytest.raises(Exception):  # noqa: B017 - alembic wraps the DB error
        command.downgrade(_alembic(), "0003_schema_consistency")
    assert (
        _scalar(migrated_engine, "SELECT version_num FROM alembic_version")
        == "0006_chunks_embedding_hnsw"
    )

    with migrated_engine.begin() as connection:
        connection.execute(text("DELETE FROM papers WHERE session_id IS NOT NULL"))
    command.downgrade(_alembic(), "0003_schema_consistency")
    assert (
        _scalar(migrated_engine, "SELECT version_num FROM alembic_version")
        == "0003_schema_consistency"
    )
    # session_id columns are gone after downgrade.
    assert (
        _scalar(
            migrated_engine,
            """
            SELECT count(*) FROM information_schema.columns
            WHERE table_name = 'papers' AND column_name = 'session_id'
            """,
        )
        == 0
    )
