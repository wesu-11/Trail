"""PostgreSQL + pgvector retrieval integration tests.

These run the real ``PgVectorRetriever`` against a real PostgreSQL server with
the ``vector`` extension, exercising the ``<=>`` cosine operator and filters
that SQLite cannot.  They are skipped unless ``TRAIL_TEST_DATABASE_URL`` points
at a PostgreSQL database (the vector extension is created if possible):

    TRAIL_TEST_DATABASE_URL=postgresql+psycopg://postgres@localhost/trail_test \
        python -m pytest tests/test_pgvector_integration.py

The database is treated as disposable: the tables are dropped afterwards.
"""

from __future__ import annotations

import os
import uuid

import pytest
from app.db import Base, create_engine_and_session_factory
from app.models import Chunk, Document, Paper
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from rag.retrieval import PgVectorRetriever
from rag.tests.helpers import DIMENSION, HashingEmbedder, hashed_vector

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()
INDEX_VERSION = "pg-integration-index"

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; PostgreSQL integration test skipped",
)


@pytest.fixture(scope="module")
def engine():
    engine, _ = create_engine_and_session_factory(DATABASE_URL)
    try:
        with engine.connect() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            connection.commit()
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
def factory(engine):
    from sqlalchemy.orm import sessionmaker

    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def _seed_paper(session, *, index_version: str = INDEX_VERSION, external_id="2401.1"):
    paper = Paper(
        id=uuid.uuid4(),
        source="arxiv",
        external_id=external_id,
        title="Test paper",
        authors=["A. Author"],
        status="ready",
        pdf_url="https://arxiv.org/pdf/2401.1",
        index_version=index_version,
    )
    document = Document(
        id=uuid.uuid4(),
        paper_id=paper.id,
        storage_path="/tmp/paper.pdf",
        content_hash="a" * 64,
        parser_name="test",
        parser_version="1",
        warnings=[],
        embedding_model="all-MiniLM-L6-v2",
        embedding_revision="test-revision",
        embedding_dim=DIMENSION,
        embedding_normalized=True,
        chunking_version="v1",
        index_version=index_version,
        status="extracted",
    )
    session.add_all([paper, document])
    session.flush()
    return paper, document


def _seed_chunk(
    session, paper, document, index: int, text: str, index_version=INDEX_VERSION
):
    chunk = Chunk(
        id=uuid.uuid4(),
        document_id=document.id,
        paper_id=paper.id,
        chunk_index=index,
        text=text,
        embedding=hashed_vector(text),
        embedding_model="all-MiniLM-L6-v2",
        embedding_revision="test-revision",
        embedding_dim=DIMENSION,
        embedding_normalized=True,
        index_version=index_version,
        chunking_version="v1",
        section_path="3 Method",
        page_start=4,
        page_end=4,
    )
    session.add(chunk)
    session.flush()
    return chunk


def _seed(session):
    paper, document = _seed_paper(session)
    dropout = _seed_chunk(
        session, paper, document, 0, "We use a dropout rate of 0.5 in every layer."
    )
    optimizer = _seed_chunk(
        session,
        paper,
        document,
        1,
        "The optimizer is Adam with a learning rate of 1e-4.",
    )
    stale = _seed_chunk(
        session,
        paper,
        document,
        2,
        "We use a dropout rate of 0.5 in every layer.",
        index_version="old-index",
    )
    session.commit()
    return paper, dropout, optimizer, stale


def test_postgres_retrieval_orders_by_cosine_distance(factory):
    session = factory()
    paper, dropout, _, _ = _seed(session)
    session.close()

    results = PgVectorRetriever(HashingEmbedder(), factory).retrieve(
        "We use a dropout rate of 0.5 in every layer.",
        [paper.id],
        5,
        INDEX_VERSION,
    )

    assert results
    assert results[0].chunk_id == dropout.id
    assert results[0].section_path == "3 Method"
    assert results[0].page_start == 4
    scores = [chunk.score for chunk in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0001 <= score <= 1.0001 for score in scores)


def test_postgres_retrieval_filters_index_version(factory):
    session = factory()
    paper, dropout, optimizer, stale = _seed(session)
    session.close()

    results = PgVectorRetriever(HashingEmbedder(), factory).retrieve(
        "dropout rate", [paper.id], 10, INDEX_VERSION
    )
    ids = {chunk.chunk_id for chunk in results}
    assert stale.id not in ids
    assert ids == {dropout.id, optimizer.id}


def test_postgres_retrieval_enforces_paper_scope(factory):
    session = factory()
    paper, _, _, _ = _seed(session)
    other, other_document = _seed_paper(session, external_id="2401.2")
    other_chunk = _seed_chunk(
        session,
        other,
        other_document,
        0,
        "We use a dropout rate of 0.5 in every layer.",
    )
    session.commit()
    session.close()

    results = PgVectorRetriever(HashingEmbedder(), factory).retrieve(
        "dropout rate", [paper.id], 10, INDEX_VERSION
    )
    assert other_chunk.id not in {chunk.chunk_id for chunk in results}
    assert all(chunk.paper_id == paper.id for chunk in results)


def test_postgres_retrieval_respects_limit(factory):
    session = factory()
    paper, _, _, _ = _seed(session)
    session.close()

    results = PgVectorRetriever(HashingEmbedder(), factory).retrieve(
        "dropout", [paper.id], 1, INDEX_VERSION
    )
    assert len(results) == 1


def test_postgres_embedding_column_is_vector_type(engine):
    with engine.connect() as connection:
        column_type = connection.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
            )
        ).scalar_one()
    assert column_type == "vector(384)"
