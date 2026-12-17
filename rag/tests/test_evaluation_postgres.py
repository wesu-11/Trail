"""Read-only resolver/index compatibility checks against disposable PostgreSQL."""

from __future__ import annotations

import os
import uuid

import pytest
from app.db import create_engine_and_session_factory
from app.models import Chunk
from sqlalchemy import select

from rag.evaluation import load_cases, paper_index_resolver_from_session_factory

DATABASE_URL = os.environ.get("TRAIL_TEST_DATABASE_URL", "").strip()
pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TRAIL_TEST_DATABASE_URL is not set; PostgreSQL resolver tests skipped",
)


@pytest.fixture(scope="module")
def pg():
    engine, factory = create_engine_and_session_factory(DATABASE_URL)
    try:
        yield engine, factory
    finally:
        engine.dispose()


def test_external_arxiv_resolution_uses_session_and_current_v4_chunks(pg):
    _, factory = pg
    cases = load_cases("rag/evaluation_dataset.json")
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
