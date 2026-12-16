"""End-to-end RAG integration through the existing FastAPI routes and QAService.

Uses the real retriever, context builder and citation validator with a mock LLM
over a file-backed SQLite database (the pgvector column degrades to JSON on
SQLite, and the retriever's cosine fallback handles it).
"""

from __future__ import annotations

import os
import uuid

# The backend's module-level ``app = create_app()`` runs on import.  Point it at
# a throwaway SQLite config before app.main is imported.
os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("RAG_SERVICES_FACTORY", "")

import pytest
from app.config import Settings
from app.db import Base, create_engine_and_session_factory
from app.interfaces import AppServices, GenerationError, RagServices
from app.main import create_app
from app.models import Chunk, Document, Paper, ResearchSession
from app.services.session_service import hash_session_token
from fastapi.testclient import TestClient

from rag.context import TrailContextBuilder
from rag.generation import MockLLMProvider
from rag.retrieval import PgVectorRetriever
from rag.services import build_generator
from rag.tests.helpers import (
    DIMENSION,
    FakeDiscovery,
    HashingEmbedder,
    StubIngestion,
    hashed_vector,
)
from rag.validation import TrailCitationValidator

CHUNK_TEXTS = [
    "We use a dropout rate of 0.5 in every layer of the encoder.",
    "The optimizer is Adam with a learning rate of 1e-4 for all experiments.",
    "Our model reaches 87.3 accuracy on the held-out test split.",
]


@pytest.fixture
def app_env(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'trail.db'}",
        data_dir=str(tmp_path),
        rag_services_factory="",
        llm_provider="mock",
        embedding_revision=HashingEmbedder.revision,
    )
    engine, factory = create_engine_and_session_factory(settings.database_url)
    Base.metadata.create_all(engine)

    embedder = HashingEmbedder()
    generator = MockLLMProvider()
    services = AppServices(
        discovery=FakeDiscovery(),
        rag=RagServices(
            ingestion=StubIngestion(),
            retriever=PgVectorRetriever(embedder, factory),
            context_builder=TrailContextBuilder(),
            generator=generator,
            validator=TrailCitationValidator(),
        ),
    )
    application = create_app(
        settings=settings,
        services=services,
        session_factory=factory,
    )
    with TestClient(application) as client:
        yield {
            "client": client,
            "settings": settings,
            "factory": factory,
            "generator": generator,
        }
    Base.metadata.drop_all(engine)
    engine.dispose()


def _client_session_id(factory, client):
    """Establish the client's anonymous session and return its row id."""

    response = client.get("/api/v1/library/papers")
    assert response.status_code == 200, response.text
    token = client.cookies.get("trail_session")
    assert token, "session cookie was not set"
    session = factory()
    try:
        from sqlalchemy import select

        research_session = session.scalar(
            select(ResearchSession).where(
                ResearchSession.token_hash == hash_session_token(token)
            )
        )
        assert research_session is not None
        return research_session.id
    finally:
        session.close()


def _seed_paper(factory, settings, texts=CHUNK_TEXTS, client=None):
    session = factory()
    session_id = _client_session_id(factory, client) if client is not None else None
    paper = Paper(
        id=uuid.uuid4(),
        session_id=session_id,
        source="arxiv",
        external_id="2401.00001",
        title="Example Paper",
        authors=["First Author"],
        status="ready",
        pdf_url="https://arxiv.org/pdf/2401.00001",
        index_version=settings.index_version,
    )
    document = Document(
        id=uuid.uuid4(),
        paper_id=paper.id,
        session_id=session_id,
        storage_path="/tmp/paper.pdf",
        content_hash="a" * 64,
        parser_name="test",
        parser_version="1",
        warnings=[],
        embedding_model="all-MiniLM-L6-v2",
        embedding_revision=settings.embedding_revision,
        embedding_dim=DIMENSION,
        embedding_normalized=True,
        chunking_version="v1",
        index_version=settings.index_version,
        status="extracted",
    )
    session.add_all([paper, document])
    session.flush()
    chunks = []
    for index, text in enumerate(texts):
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=document.id,
            paper_id=paper.id,
            session_id=session_id,
            chunk_index=index,
            text=text,
            embedding=hashed_vector(text),
            embedding_model="all-MiniLM-L6-v2",
            embedding_revision=settings.embedding_revision,
            embedding_dim=DIMENSION,
            embedding_normalized=True,
            index_version=settings.index_version,
            chunking_version="v1",
            section_path=f"{index + 1} Section",
            page_start=index + 1,
            page_end=index + 1,
        )
        session.add(chunk)
        chunks.append(chunk)
    session.commit()
    paper_id = paper.id
    chunk_data = [(chunk.id, chunk.text, chunk.section_path) for chunk in chunks]
    session.close()
    return paper_id, chunk_data


def _ask(client, paper_id, question="What dropout rate was used?"):
    return client.post(
        "/api/v1/ask", json={"paper_id": str(paper_id), "question": question}
    )


def test_search_route_uses_real_retriever(app_env):
    paper_id, chunk_data = _seed_paper(
        app_env["factory"], app_env["settings"], client=app_env["client"]
    )
    response = app_env["client"].post(
        "/api/v1/search",
        json={
            "paper_id": str(paper_id),
            "query": CHUNK_TEXTS[0],
            "limit": 2,
        },
    )
    assert response.status_code == 200, response.text
    results = response.json()["results"]
    assert len(results) == 2
    assert results[0]["chunk_id"] == str(chunk_data[0][0])
    assert results[0]["score"] >= results[1]["score"]
    assert results[0]["section_path"] == "1 Section"


def test_ask_route_returns_verified_answer_with_real_pipeline(app_env):
    paper_id, chunk_data = _seed_paper(
        app_env["factory"], app_env["settings"], client=app_env["client"]
    )
    chunk_id, text, section = chunk_data[0]
    app_env["generator"].output = {
        "answer": "The dropout rate is 0.5.",
        "claims": [
            {
                "text": "The dropout rate is 0.5.",
                "chunk_id": str(chunk_id),
                "quote": "dropout rate of 0.5",
            }
        ],
        "insufficient_evidence": False,
        "reason": None,
    }

    response = _ask(app_env["client"], paper_id)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verification_status"] == "verified"
    assert body["insufficient_evidence"] is False
    assert body["answer"] == "The dropout rate is 0.5."
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    assert citation["chunk_id"] == str(chunk_id)
    assert citation["section_path"] == section
    assert citation["page_start"] == 1
    assert citation["quote"] == "dropout rate of 0.5"

    stored = app_env["client"].get(f"/api/v1/answers/{body['answer_id']}")
    assert stored.status_code == 200
    assert stored.json()["citations"][0]["chunk_id"] == str(chunk_id)


def test_ask_route_partial_drops_unsupported_prose(app_env):
    paper_id, chunk_data = _seed_paper(
        app_env["factory"], app_env["settings"], client=app_env["client"]
    )
    chunk_id = chunk_data[0][0]
    app_env["generator"].output = {
        "answer": "Dropout is 0.5 and there are 99 layers.",
        "claims": [
            {
                "text": "Dropout is 0.5.",
                "chunk_id": str(chunk_id),
                "quote": "dropout rate of 0.5",
            },
            {
                "text": "There are 99 layers.",
                "chunk_id": str(chunk_id),
                "quote": "there are 99 layers in the model",
            },
        ],
        "insufficient_evidence": False,
        "reason": None,
    }

    body = _ask(app_env["client"], paper_id).json()
    assert body["verification_status"] == "partial"
    assert len(body["citations"]) == 1
    assert "99 layers" not in body["answer"]
    assert body["answer"] == "Dropout is 0.5."


def test_ask_route_all_unsupported_is_insufficient(app_env):
    paper_id, chunk_data = _seed_paper(
        app_env["factory"], app_env["settings"], client=app_env["client"]
    )
    chunk_id = chunk_data[0][0]
    app_env["generator"].output = {
        "answer": "The model has 99 layers.",
        "claims": [
            {
                "text": "The model has 99 layers.",
                "chunk_id": str(chunk_id),
                "quote": "there are 99 layers in the model",
            }
        ],
        "insufficient_evidence": False,
        "reason": None,
    }

    body = _ask(app_env["client"], paper_id).json()
    assert body["verification_status"] == "insufficient"
    assert body["insufficient_evidence"] is True
    assert body["citations"] == []
    assert "99 layers" not in body["answer"]


def test_ask_route_provider_failure_is_502_not_abstention(app_env):
    paper_id, _ = _seed_paper(
        app_env["factory"], app_env["settings"], client=app_env["client"]
    )
    app_env["generator"].error = GenerationError("provider down", code="provider_error")

    response = _ask(app_env["client"], paper_id)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_error"


def test_ask_route_missing_paper_is_404(app_env):
    response = _ask(app_env["client"], uuid.uuid4())
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "paper_not_found"


def test_build_generator_selects_provider():
    settings = Settings(llm_provider="mock", rag_services_factory="")
    assert isinstance(build_generator(settings), MockLLMProvider)

    # Missing credential in settings -> unavailable, never a silent mock.
    gemini_settings = Settings(
        llm_provider="gemini", rag_services_factory="", gemini_api_key=None
    )
    generator = build_generator(gemini_settings)
    assert generator.provider_name == "unavailable"
    assert not isinstance(generator, MockLLMProvider)


ATTENTION_CONCATENATED = (
    "Multi-headattentionallowsthemodeltojointlyattendtoinformationfrom"
    "differentrepresentationsubspacesatdifferentpositions."
)


def test_ask_route_verifies_spaced_quote_from_concatenated_extraction(app_env):
    paper_id, chunk_data = _seed_paper(
        app_env["factory"],
        app_env["settings"],
        texts=[ATTENTION_CONCATENATED],
        client=app_env["client"],
    )
    chunk_id, source_text, section = chunk_data[0]
    app_env["generator"].output = {
        "answer": "The model uses multi-head attention.",
        "claims": [
            {
                "text": "The model uses multi-head attention.",
                "chunk_id": str(chunk_id),
                "quote": (
                    "Multi-head attention allows the model to jointly attend "
                    "to information"
                ),
            }
        ],
        "insufficient_evidence": False,
        "reason": None,
    }

    response = _ask(app_env["client"], paper_id)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verification_status"] == "verified"
    assert body["insufficient_evidence"] is False
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    # The citation is an exact source span with page/section metadata intact.
    assert citation["quote"] in source_text
    assert " " not in citation["quote"]
    assert citation["section_path"] == section
    assert citation["page_start"] == 1
    assert citation["chunk_id"] == str(chunk_id)
