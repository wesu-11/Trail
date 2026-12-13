"""End-to-end ingestion of the real "Attention Is All You Need" paper.

Opt-in integration test: requires ``TRAIL_TEST_DATABASE_URL`` (PostgreSQL with
pgvector), the real ``all-MiniLM-L6-v2`` model, and the paper PDF - taken from
``TRAIL_TEST_PAPER_PDF`` when set, otherwise downloaded once from arXiv.  It is
skipped in the normal suite.

    TRAIL_TEST_DATABASE_URL=postgresql+psycopg://postgres@localhost/trail_test \
    TRAIL_TEST_PAPER_PDF=/path/to/1706.03762.pdf \
        python -m pytest tests/test_real_paper_integration.py
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import httpx
import pytest
from app.config import Settings
from app.db import Base, create_engine_and_session_factory
from app.interfaces import IngestionRequest
from app.models import Chunk, Document, Paper
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from rag.embeddings import MiniLMEmbedder
from rag.ingestion.config import IngestionConfig
from rag.ingestion.context import build_embedding_input
from rag.ingestion.download import PdfDownloader
from rag.ingestion.pipeline import TrailIngestionPipeline
from rag.retrieval import PgVectorRetriever

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()
PDF_URL = "https://arxiv.org/pdf/1706.03762"
EXTERNAL_ID = "1706.03762"
TITLE = "Attention Is All You Need"
QUESTION = "Why is dot product attention faster than additive attention?"

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; real-paper integration test skipped",
)

pytest.importorskip("sentence_transformers")


@pytest.fixture(scope="module")
def paper_pdf() -> bytes:
    local = os.environ.get("TRAIL_TEST_PAPER_PDF", "").strip()
    if local:
        return Path(local).read_bytes()
    try:
        response = httpx.get(
            PDF_URL,
            follow_redirects=True,
            timeout=60.0,
            headers={"User-Agent": "Trail/0.1 (integration test)"},
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        pytest.skip(f"the arXiv PDF is unavailable: {exc}")
    return response.content


@pytest.fixture(scope="module")
def engine():
    engine, _ = create_engine_and_session_factory(DATABASE_URL)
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
def factory(engine):
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def _embedder(settings) -> MiniLMEmbedder:
    instance = MiniLMEmbedder.from_settings(settings)
    try:
        _ = instance.model
    except Exception as exc:  # noqa: BLE001 - offline/model errors skip the test
        pytest.skip(f"all-MiniLM-L6-v2 is unavailable: {exc}")
    return instance


def _persist(factory, request: IngestionRequest, result):
    session = factory()
    try:
        paper = Paper(
            id=request.paper_id,
            source="arxiv",
            external_id=EXTERNAL_ID,
            title=TITLE,
            authors=[],
            status="ready",
            pdf_url=request.pdf_url,
            index_version=result.index_version,
        )
        document = Document(
            id=request.document_id,
            paper_id=paper.id,
            storage_path=result.storage_path,
            content_hash=result.content_hash,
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
            page_count=result.page_count,
        )
        session.add_all([paper, document])
        session.flush()
        for draft in result.chunks:
            session.add(
                Chunk(
                    id=uuid.uuid4(),
                    document_id=document.id,
                    paper_id=paper.id,
                    chunk_index=draft.chunk_index,
                    text=draft.text,
                    embedding=draft.embedding,
                    embedding_model=result.embedding_model,
                    embedding_revision=result.embedding_revision,
                    embedding_dim=result.embedding_dim,
                    embedding_normalized=result.embedding_normalized,
                    index_version=result.index_version,
                    chunking_version=result.chunking_version,
                    section_path=draft.section_path,
                    section_level=draft.section_level,
                    page_start=draft.page_start,
                    page_end=draft.page_end,
                    char_start=draft.char_start,
                    char_end=draft.char_end,
                    token_count=draft.token_count,
                    quality_flags=draft.quality_flags,
                    metadata_json=draft.metadata,
                )
            )
        session.commit()
        return paper.id
    finally:
        session.close()


def test_ingests_the_real_paper_and_retrieves(tmp_path, factory, paper_pdf):
    settings = Settings(database_url=DATABASE_URL, data_dir=str(tmp_path))
    embedder = _embedder(settings)
    config = IngestionConfig.from_settings(settings)

    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=paper_pdf,
        )
    )
    pipeline = TrailIngestionPipeline(
        config,
        embedder=embedder,
        downloader=PdfDownloader(
            client=httpx.Client(transport=transport), sleep=lambda _: None
        ),
        token_counter=embedder.count_tokens,
    )
    request = IngestionRequest(
        paper_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        external_id=EXTERNAL_ID,
        pdf_url=f"https://arxiv.test/{EXTERNAL_ID}.pdf",
        title=TITLE,
        authors=[],
        data_dir=str(tmp_path),
        deadline_seconds=600.0,
    )

    result = pipeline.process(request)

    assert result.chunks
    assert result.embedding_model == embedder.model_name
    assert result.embedding_revision == embedder.revision
    tokenizer = embedder.model.tokenizer
    for draft in result.chunks:
        assert draft.text.strip()
        assert draft.char_end > draft.char_start
        embedding_input = build_embedding_input(
            draft.text,
            policy=config.embedding_input_policy,
            title=TITLE,
            section_path=draft.section_path,
        )
        assert (
            len(
                tokenizer(embedding_input, add_special_tokens=True, truncation=False)[
                    "input_ids"
                ]
            )
            <= embedder.max_tokens
        )

    paper_id = _persist(factory, request, result)
    retrieved = PgVectorRetriever(embedder, factory).retrieve(
        QUESTION, [paper_id], 5, result.index_version
    )
    assert len(retrieved) == 5
    assert all(chunk.paper_id == paper_id for chunk in retrieved)
    scores = [chunk.score for chunk in retrieved]
    assert scores == sorted(scores, reverse=True)
    assert all(chunk.text for chunk in retrieved)
