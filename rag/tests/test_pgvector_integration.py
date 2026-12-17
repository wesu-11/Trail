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
import time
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

# The backend's module-level ``app = create_app()`` runs when app.main is
# imported below; point it at a throwaway SQLite config first (the test app
# itself is built explicitly against PostgreSQL).
os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("RAG_SERVICES_FACTORY", "")

from app.config import Settings, build_index_version  # noqa: E402
from app.interfaces import AppServices, RagServices  # noqa: E402
from app.main import create_app  # noqa: E402
from app.models import ResearchSession  # noqa: E402
from app.services.session_service import hash_session_token  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from rag.context import TrailContextBuilder  # noqa: E402
from rag.generation import MockLLMProvider  # noqa: E402
from rag.tests.helpers import FakeDiscovery, SettingsMetadataIngestion  # noqa: E402
from rag.validation import TrailCitationValidator  # noqa: E402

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


def _derived_index_version(chunking_version: str) -> str:
    return build_index_version(
        embedding_model="all-MiniLM-L6-v2",
        embedding_revision="test-revision",
        embedding_dim=DIMENSION,
        embedding_normalized=True,
        chunking_version=chunking_version,
        text_normalization_version="v1",
        embedding_input_policy="plain-text",
    )


V2_TEXTS = [
    "Old v2 chunk: we use a dropout rate of 0.5 in every layer.",
    "Old v2 chunk: the optimizer is Adam with a learning rate of 1e-4.",
]
V4_TEXTS = [
    "We use a dropout rate of 0.5 in every layer of the encoder.",
    "The optimizer is Adam with a learning rate of 1e-4 for all experiments.",
]


def _seed_v2_paper(factory, client, index_version: str):
    """Insert a ready paper indexed with the v2 chunking in the client session."""

    # Establish the anonymous browser session the API will scope to.
    assert client.get("/api/v1/library/papers").status_code == 200
    token = client.cookies.get("trail_session")
    assert token, "session cookie was not set"
    session = factory()
    try:
        research_session = session.scalar(
            select(ResearchSession).where(
                ResearchSession.token_hash == hash_session_token(token)
            )
        )
        assert research_session is not None
        paper = Paper(
            id=uuid.uuid4(),
            session_id=research_session.id,
            source="arxiv",
            external_id="2401.00001",
            title="Example Paper",
            authors=["First Author"],
            status="ready",
            pdf_url="https://arxiv.org/pdf/2401.00001",
            index_version=index_version,
        )
        document = Document(
            id=uuid.uuid4(),
            paper_id=paper.id,
            session_id=research_session.id,
            storage_path="/tmp/v2-paper.pdf",
            content_hash="a" * 64,
            parser_name="test",
            parser_version="1",
            warnings=[],
            embedding_model="all-MiniLM-L6-v2",
            embedding_revision="test-revision",
            embedding_dim=DIMENSION,
            embedding_normalized=True,
            chunking_version="v2",
            index_version=index_version,
            status="extracted",
        )
        session.add_all([paper, document])
        session.flush()
        old_chunk_ids = []
        for index, chunk_text in enumerate(V2_TEXTS):
            chunk = Chunk(
                id=uuid.uuid4(),
                document_id=document.id,
                paper_id=paper.id,
                session_id=research_session.id,
                chunk_index=index,
                text=chunk_text,
                embedding=hashed_vector(chunk_text),
                embedding_model="all-MiniLM-L6-v2",
                embedding_revision="test-revision",
                embedding_dim=DIMENSION,
                embedding_normalized=True,
                index_version=index_version,
                chunking_version="v2",
                section_path="3 Method",
                page_start=1,
                page_end=1,
            )
            session.add(chunk)
            old_chunk_ids.append(chunk.id)
        session.commit()
        return paper.id, document.id, old_chunk_ids
    finally:
        session.close()


def test_v2_paper_force_reingests_to_v4_and_retrieves_only_v4(factory, tmp_path):
    """Complete v2 -> v4 flow against real PostgreSQL + pgvector."""

    settings = Settings(
        database_url=DATABASE_URL,
        data_dir=str(tmp_path),
        rag_services_factory="",
        embedding_revision="test-revision",
    )
    v2_index = _derived_index_version("v2")
    assert settings.chunking_version == "v4"
    assert settings.index_version == _derived_index_version("v4")
    assert "__chunk-v2" in v2_index and "__chunk-v4" in settings.index_version

    ingestion = SettingsMetadataIngestion(
        embedding_model=settings.embedding_model,
        embedding_revision=settings.embedding_revision,
        embedding_dim=settings.embedding_dim,
        embedding_normalized=settings.embedding_normalized,
        index_version=settings.index_version,
        chunking_version=settings.chunking_version,
        texts=V4_TEXTS,
    )
    embedder = HashingEmbedder()
    application = create_app(
        settings=settings,
        services=AppServices(
            discovery=FakeDiscovery(),
            rag=RagServices(
                ingestion=ingestion,
                retriever=PgVectorRetriever(embedder, factory),
                context_builder=TrailContextBuilder(),
                generator=MockLLMProvider(),
                validator=TrailCitationValidator(),
            ),
        ),
        session_factory=factory,
    )

    with TestClient(application) as client:
        paper_id, old_document_id, old_chunk_ids = _seed_v2_paper(
            factory, client, v2_index
        )

        # Before re-ingestion the v2 paper is neither reusable nor searchable.
        stale = client.post(
            "/api/v1/library/papers", json={"external_id": "2401.00001"}
        )
        assert stale.status_code == 422, stale.text
        assert stale.json()["error"]["code"] == "index_version_mismatch"
        search = client.post(
            "/api/v1/search",
            json={"paper_id": str(paper_id), "query": "dropout rate", "limit": 5},
        )
        assert search.status_code == 422, search.text

        forced = client.post(
            "/api/v1/library/papers",
            json={"external_id": "2401.00001", "force": True},
        )
        assert forced.status_code == 202, forced.text
        deadline = time.monotonic() + 10
        detail = client.get(f"/api/v1/library/papers/{paper_id}").json()
        while (
            detail["status"] in ("queued", "processing") and time.monotonic() < deadline
        ):
            time.sleep(0.01)
            detail = client.get(f"/api/v1/library/papers/{paper_id}").json()
        assert detail["status"] == "ready", detail
        assert detail["document"]["document_id"] != str(old_document_id)

        session = factory()
        try:
            paper = session.get(Paper, paper_id)
            assert paper.status == "ready"
            assert paper.index_version == settings.index_version

            document = session.scalar(
                select(Document).where(Document.paper_id == paper.id)
            )
            assert document is not None and document.id != old_document_id
            assert document.chunking_version == "v4"
            assert document.index_version == settings.index_version
            assert document.embedding_model == "all-MiniLM-L6-v2"
            assert document.embedding_dim == DIMENSION
            assert document.embedding_revision == "test-revision"
            assert document.embedding_normalized is True

            chunks = session.scalars(
                select(Chunk)
                .where(Chunk.paper_id == paper.id)
                .order_by(Chunk.chunk_index)
            ).all()
            assert [chunk.text for chunk in chunks] == V4_TEXTS
            assert all(chunk.chunking_version == "v4" for chunk in chunks)
            assert all(
                chunk.index_version == settings.index_version for chunk in chunks
            )
            new_chunk_ids = {chunk.id for chunk in chunks}
            assert new_chunk_ids.isdisjoint(old_chunk_ids)
            # No v2 rows survive anywhere for this paper.
            assert (
                session.scalar(
                    select(func.count())
                    .select_from(Chunk)
                    .where(
                        Chunk.paper_id == paper.id,
                        Chunk.index_version == v2_index,
                    )
                )
                == 0
            )
        finally:
            session.close()

        # Retrieval (real pgvector operator) serves only the rebuilt v4 chunks.
        results = PgVectorRetriever(embedder, factory).retrieve(
            "dropout rate", [paper_id], 10, settings.index_version
        )
        assert results
        assert {chunk.chunk_id for chunk in results} <= new_chunk_ids
        assert (
            PgVectorRetriever(embedder, factory).retrieve(
                "dropout rate", [paper_id], 10, v2_index
            )
            == []
        )

        api_search = client.post(
            "/api/v1/search",
            json={"paper_id": str(paper_id), "query": "dropout rate", "limit": 5},
        )
        assert api_search.status_code == 200, api_search.text
        assert {
            uuid.UUID(row["chunk_id"]) for row in api_search.json()["results"]
        } <= new_chunk_ids


def test_postgres_embedding_column_is_vector_type(engine):
    with engine.connect() as connection:
        column_type = connection.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
            )
        ).scalar_one()
    assert column_type == "vector(384)"
