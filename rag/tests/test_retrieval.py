from __future__ import annotations

import uuid

import pytest
from app.db import Base, create_engine_and_session_factory
from app.interfaces import RetrievalError
from app.models import Chunk, Document, Paper
from sqlalchemy.dialects import postgresql

from rag.retrieval import (
    PgVectorRetriever,
    build_postgres_statement,
)
from rag.tests.helpers import (
    DIMENSION,
    FailingQueryEmbedder,
    HashingEmbedder,
    hashed_vector,
)

INDEX_VERSION = "test-index"


@pytest.fixture
def db(tmp_path):
    engine, factory = create_engine_and_session_factory("sqlite://")
    Base.metadata.create_all(engine)
    yield factory
    Base.metadata.drop_all(engine)
    engine.dispose()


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


def _retriever(factory, embedder=None):
    return PgVectorRetriever(embedder or HashingEmbedder(), factory)


def test_retrieves_nearest_chunk_first(db):
    session = db()
    paper, dropout, optimizer, _ = _seed(session)
    session.close()

    results = _retriever(db).retrieve(
        "We use a dropout rate of 0.5 in every layer.", [paper.id], 5, INDEX_VERSION
    )

    assert [chunk.chunk_id for chunk in results][0] == dropout.id
    assert len(results) == 2  # the stale-index chunk is filtered out
    assert results[0].score >= results[1].score
    assert results[0].section_path == "3 Method"
    assert results[0].page_start == 4


def test_paper_scope_is_enforced(db):
    session = db()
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

    results = _retriever(db).retrieve("dropout rate", [paper.id], 10, INDEX_VERSION)
    assert other_chunk.id not in {chunk.chunk_id for chunk in results}
    assert all(chunk.paper_id == paper.id for chunk in results)


def test_limit_is_respected(db):
    session = db()
    paper, _, _, _ = _seed(session)
    session.close()
    results = _retriever(db).retrieve("dropout", [paper.id], 1, INDEX_VERSION)
    assert len(results) == 1


def test_empty_paper_ids_returns_empty(db):
    assert _retriever(db).retrieve("anything", [], 5, INDEX_VERSION) == []


def test_missing_index_version_raises(db):
    with pytest.raises(RetrievalError) as excinfo:
        _retriever(db).retrieve("anything", [uuid.uuid4()], 5, "")
    assert excinfo.value.code == "missing_index_version"


def test_embedding_failure_becomes_retrieval_error(db):
    with pytest.raises(RetrievalError) as excinfo:
        _retriever(db, FailingQueryEmbedder()).retrieve(
            "anything", [uuid.uuid4()], 5, INDEX_VERSION
        )
    assert excinfo.value.code == "query_embedding_failed"


def test_postgres_statement_uses_cosine_operator_and_filters():
    statement = build_postgres_statement(
        [uuid.uuid4()], INDEX_VERSION, 5, [0.1] * DIMENSION
    )
    sql = str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": False},
        )
    )
    assert "<=>" in sql
    assert "index_version" in sql
    assert "paper_id IN" in sql
    assert "ORDER BY" in sql
    assert "LIMIT" in sql


def _seed_incompatible(session):
    paper, document = _seed_paper(session)
    chunk = _seed_chunk(session, paper, document, 0, "A dropout rate of 0.5.")
    chunk.embedding_revision = "some-other-revision"
    session.commit()
    return paper


def test_incompatible_embedding_revision_is_rejected(db):
    session = db()
    paper = _seed_incompatible(session)
    session.close()

    with pytest.raises(RetrievalError) as excinfo:
        _retriever(db).retrieve("dropout", [paper.id], 5, INDEX_VERSION)
    assert excinfo.value.code == "index_incompatible"
    assert excinfo.value.details["incompatible_chunks"] == 1


def test_incompatible_embedding_normalization_is_rejected(db):
    session = db()
    paper, document = _seed_paper(session)
    chunk = _seed_chunk(session, paper, document, 0, "A dropout rate of 0.5.")
    chunk.embedding_normalized = False
    session.commit()
    session.close()

    with pytest.raises(RetrievalError) as excinfo:
        _retriever(db).retrieve("dropout", [paper.id], 5, INDEX_VERSION)
    assert excinfo.value.code == "index_incompatible"


def test_compatible_index_is_not_rejected(db):
    session = db()
    paper, _, _, _ = _seed(session)
    session.close()
    results = _retriever(db).retrieve("dropout", [paper.id], 5, INDEX_VERSION)
    assert results
