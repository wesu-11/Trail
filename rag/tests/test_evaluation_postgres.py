"""Read-only resolver/index compatibility checks against disposable PostgreSQL.

The database is treated as disposable (like the other PostgreSQL tests): the
fixture creates the ``vector`` extension and schema, seeds the three
evaluation papers/documents/chunks the resolver test needs, and drops the
schema afterwards.  The test is therefore independent of any pre-existing
database contents -- in CI the PostgreSQL service starts fresh, with no
papers at all.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from app.config import MINILM_EMBEDDING_REVISION, build_index_version
from app.db import Base, create_engine_and_session_factory
from app.models import Chunk, Document, Paper
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError

from rag.evaluation import load_cases, paper_index_resolver_from_session_factory
from rag.tests.helpers import DIMENSION, hashed_vector

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()
pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; PostgreSQL resolver tests skipped",
)

# ``__file__``-anchored so the dataset resolves whether pytest runs from the
# repository root or from ``rag/`` (the CI working directory).
DATASET_PATH = Path(__file__).resolve().parents[1] / "evaluation_dataset.json"

# The current v4 index contract, derived exactly as production derives it.
INDEX_VERSION = build_index_version(
    embedding_model="all-MiniLM-L6-v2",
    embedding_revision=MINILM_EMBEDDING_REVISION,
    embedding_dim=DIMENSION,
    embedding_normalized=True,
    chunking_version="v4",
    text_normalization_version="v1",
    embedding_input_policy="plain-text",
)


def _seed_evaluation_papers(factory) -> None:
    """Seed one paper/document/chunk per evaluation paper.

    Each chunk exactly covers its paper's first source-evidence span, with
    the evidence quote as its text, so the resolver's span-overlap lookup
    must return it.  Titles/metadata are placeholders; identity comes from
    the arXiv ``external_id`` and the dataset-recorded PDF checksum.
    """

    by_paper = {}
    for case in load_cases(DATASET_PATH):
        by_paper.setdefault(case.paper_id, case)
    assert len(by_paper) == 3
    with factory() as session:
        for paper_id, case in by_paper.items():
            evidence = case.source_evidence[0]
            quote = str(evidence["quote"])
            paper = Paper(
                id=uuid.uuid4(),
                source="arxiv",
                external_id=paper_id,
                title=f"Evaluation paper {paper_id}",
                authors=[],
                status="ready",
                pdf_url=f"https://arxiv.org/pdf/{paper_id}",
                index_version=INDEX_VERSION,
            )
            document = Document(
                id=uuid.uuid4(),
                paper_id=paper.id,
                storage_path=f"evaluation/{paper_id}.pdf",
                content_hash=str(evidence["source_pdf_sha256"]),
                parser_name="test",
                parser_version="1",
                warnings=[],
                embedding_model="all-MiniLM-L6-v2",
                embedding_revision=MINILM_EMBEDDING_REVISION,
                embedding_dim=DIMENSION,
                embedding_normalized=True,
                chunking_version="v4",
                index_version=INDEX_VERSION,
                status="extracted",
            )
            chunk = Chunk(
                id=uuid.uuid4(),
                document_id=document.id,
                paper_id=paper.id,
                chunk_index=0,
                section_path=str(evidence["section"]),
                page_start=int(evidence["page"]),
                page_end=int(evidence["page"]),
                char_start=int(evidence["char_start"]),
                char_end=int(evidence["char_end"]),
                token_count=len(quote.split()),
                text=quote,
                embedding=hashed_vector(quote),
                embedding_model="all-MiniLM-L6-v2",
                embedding_revision=MINILM_EMBEDDING_REVISION,
                embedding_dim=DIMENSION,
                embedding_normalized=True,
                index_version=INDEX_VERSION,
                chunking_version="v4",
            )
            session.add_all([paper, document, chunk])
        session.commit()


@pytest.fixture(scope="module")
def pg():
    # ``create_engine_and_session_factory`` reads Settings for its PostgreSQL
    # pool sizes; a throwaway SQLite URL keeps that working in CI, where no
    # DATABASE_URL/.env is configured (the engine itself binds to
    # TRAIL_TEST_DATABASE_URL).
    os.environ.setdefault("DATABASE_URL", "sqlite://")
    engine, factory = create_engine_and_session_factory(DATABASE_URL)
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
    try:
        _seed_evaluation_papers(factory)
        yield engine, factory
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_external_arxiv_resolution_uses_session_and_current_v4_chunks(pg):
    _, factory = pg
    cases = load_cases(DATASET_PATH)
    resolver = paper_index_resolver_from_session_factory(factory)
    by_paper = {}
    for case in cases:
        by_paper.setdefault(case.paper_id, case)

    assert len(by_paper) == 3
    for case in by_paper.values():
        evidence = case.source_evidence[0]
        with factory() as session:
            paper = resolver(case.paper_id)
            assert paper.index_version.endswith(
                "__chunk-v4__textnorm-v1__input-plain-text"
            )
            chunks = list(
                session.scalars(
                    select(Chunk).where(
                        Chunk.paper_id == paper.paper_id,
                        Chunk.index_version == paper.index_version,
                    )
                ).all()
            )
            assert chunks
        candidates = resolver.resolve_source_chunks(
            case.paper_id,
            session_id=None,
            index_version=paper.index_version,
            spans=[evidence],
        )
        assert candidates[0]["chunk_ids"]
        assert candidates[0]["status"] == "needs_review"
        with pytest.raises(LookupError, match="not found"):
            resolver(case.paper_id, session_id=str(uuid.uuid4()))
