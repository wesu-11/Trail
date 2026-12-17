from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.api.deps import get_research_session_id
from app.api.session_middleware import SessionMiddleware
from app.config import Settings
from app.errors import AppError
from app.main import create_app
from app.models import Answer, Chunk, Citation, Document, Paper, Query, ResearchSession
from app.services.library_service import INGESTION_REGISTRY
from app.services.qa_service import QAService
from app.services.session_service import (
    cleanup_expired_sessions,
    hash_session_token,
)


def _second_client(app) -> TestClient:
    """An independent TestClient = an independent browser session/cookie jar."""

    return TestClient(app)


def _add(client, external_id="2401.00001"):
    from tests.conftest import wait_for_paper

    response = client.post("/api/v1/library/papers", json={"external_id": external_id})
    assert response.status_code in (200, 202), response.text
    body = response.json()
    if response.status_code == 200:
        return body
    detail = wait_for_paper(client, body["paper_id"])
    assert detail["status"] == "ready", detail
    return {
        **body,
        **detail,
        "document_id": (detail.get("document") or {}).get("document_id"),
    }


def _library_ids(client):
    response = client.get("/api/v1/library/papers")
    assert response.status_code == 200, response.text
    return [item["paper_id"] for item in response.json()["items"]]


def _session_id_for(client, factory) -> uuid.UUID:
    token = client.cookies.get("trail_session")
    assert token
    session = factory()
    try:
        research_session = session.scalar(
            select(ResearchSession).where(
                ResearchSession.token_hash == hash_session_token(token)
            )
        )
        assert research_session is not None
        return research_session.id
    finally:
        session.close()


def _seed_session_paper(
    factory, settings, *, session_id=None, last_seen=None, status="ready"
):
    session = factory()
    try:
        research_session = ResearchSession(
            token_hash=hash_session_token(uuid.uuid4().hex),
            created_at=datetime.now(UTC),
            last_seen_at=last_seen or datetime.now(UTC),
        )
        session.add(research_session)
        session.flush()
        sid = session_id or research_session.id
        paper = Paper(
            id=uuid.uuid4(),
            session_id=sid,
            source="arxiv",
            external_id="2401.00002",
            title="Seeded Paper",
            authors=[],
            pdf_url="https://arxiv.org/pdf/2401.00002",
            status=status,
            index_version=settings.index_version,
            processing_started_at=datetime.now(UTC) if status == "processing" else None,
        )
        document = Document(
            id=uuid.uuid4(),
            paper_id=paper.id,
            session_id=sid,
            storage_path="/tmp/seeded.pdf",
            content_hash="b" * 64,
            parser_name="test",
            parser_version="1",
            warnings=[],
            embedding_model="all-MiniLM-L6-v2",
            embedding_revision="test-revision",
            embedding_dim=384,
            embedding_normalized=True,
            chunking_version=settings.chunking_version,
            index_version=settings.index_version,
            status="extracted",
        )
        session.add_all([paper, document])
        session.flush()
        chunk = Chunk(
            id=uuid.uuid4(),
            document_id=document.id,
            paper_id=paper.id,
            session_id=sid,
            chunk_index=0,
            text="Seeded chunk text about dropout.",
            embedding=[0.01] * 384,
            embedding_model="all-MiniLM-L6-v2",
            embedding_revision="test-revision",
            embedding_dim=384,
            embedding_normalized=True,
            index_version=settings.index_version,
            chunking_version=settings.chunking_version,
        )
        session.add(chunk)
        session.commit()
        return research_session.id, paper.id
    finally:
        session.close()


# -- session establishment / persistence ------------------------------------


def test_session_cookie_is_httponly_browser_session_cookie(client):
    response = client.get("/api/v1/library/papers")
    assert response.status_code == 200
    set_cookie = response.headers.get("set-cookie", "")
    assert "trail_session=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "Path=/" in set_cookie
    # Browser-session cookie: no persistent expiry.
    assert "Max-Age" not in set_cookie
    assert "Expires" not in set_cookie
    assert client.cookies.get("trail_session")


def test_session_persists_across_requests(app, db):
    _, factory = db
    client = _second_client(app)
    added = _add(client)
    token_before = client.cookies.get("trail_session")

    assert _library_ids(client) == [added["paper_id"]]
    assert client.get(f"/api/v1/library/papers/{added['paper_id']}").status_code == 200
    # Same cookie (same session) across refreshes/navigation.
    assert client.cookies.get("trail_session") == token_before
    assert _session_id_for(client, factory) is not None


def test_new_session_starts_with_empty_library(app):
    client_a = _second_client(app)
    _add(client_a)

    client_b = _second_client(app)
    assert _library_ids(client_b) == []
    assert client_b.cookies.get("trail_session") != client_a.cookies.get(
        "trail_session"
    )


def test_only_token_hash_is_stored(app, db, settings):
    _, factory = db
    client = _second_client(app)
    client.get("/api/v1/library/papers")
    token = client.cookies.get("trail_session")
    assert token

    session = factory()
    try:
        stored = session.scalars(select(ResearchSession)).all()
        assert len(stored) == 1
        assert stored[0].token_hash == hash_session_token(token)
        assert stored[0].token_hash != token
        assert str(stored[0].id) not in token
    finally:
        session.close()


def test_prod_cookie_flags_secure_and_samesite_none(app, settings, bundle, db):
    _, factory = db
    prod_settings = settings.model_copy(
        update={
            "environment": "production",
            "session_cookie_secure": True,
            "session_cookie_samesite": "none",
            "cors_origins": ["https://example.pages.dev"],
        }
    )
    prod_app = create_app(
        settings=prod_settings, services=bundle.app_services(), session_factory=factory
    )
    response = TestClient(prod_app).get("/api/v1/library/papers")
    set_cookie = response.headers.get("set-cookie", "")
    assert "Secure" in set_cookie
    assert "SameSite=none" in set_cookie
    assert "HttpOnly" in set_cookie


def test_expired_session_rotates_to_fresh_empty_library(app, db, settings):
    _, factory = db
    client = _second_client(app)
    added = _add(client)
    old_session_id = _session_id_for(client, factory)

    session = factory()
    try:
        research_session = session.get(ResearchSession, old_session_id)
        research_session.last_seen_at = datetime.now(UTC) - timedelta(hours=25)
        session.commit()
    finally:
        session.close()

    assert _library_ids(client) == []
    # Rotated: new cookie, old session row (and its papers) gone.
    session = factory()
    try:
        assert session.get(ResearchSession, old_session_id) is None
        assert session.get(Paper, uuid.UUID(added["paper_id"])) is None
    finally:
        session.close()


# -- isolation ----------------------------------------------------------------


def test_two_sessions_have_independent_libraries(app, db, bundle):
    client_a = _second_client(app)
    client_b = _second_client(app)
    added_a = _add(client_a)
    added_b = _add(client_b)

    # Same arXiv paper, two private copies with distinct identities.
    assert added_a["paper_id"] != added_b["paper_id"]
    assert _library_ids(client_a) == [added_a["paper_id"]]
    assert _library_ids(client_b) == [added_b["paper_id"]]
    # Duplicate handling did not short-circuit across sessions.
    assert len(bundle.ingestion.calls) == 2
    # Re-adding within a session reuses its own copy.
    again = _add(client_a)
    assert again["paper_id"] == added_a["paper_id"]
    assert again["reused"] is True
    assert len(bundle.ingestion.calls) == 2


def test_cross_session_access_is_rejected(app, ready_paper):
    other = _second_client(app)
    paper_id = ready_paper["paper_id"]

    assert other.get(f"/api/v1/library/papers/{paper_id}").status_code == 404
    search = other.post(
        "/api/v1/search", json={"paper_id": paper_id, "query": "dropout"}
    )
    assert search.status_code == 404
    assert search.json()["error"]["code"] == "paper_not_found"
    ask = other.post(
        "/api/v1/ask", json={"paper_id": paper_id, "question": "What dropout?"}
    )
    assert ask.status_code == 404


def test_cross_session_answer_access_is_rejected(client, app, ready_paper):
    asked = client.post(
        "/api/v1/ask",
        json={"paper_id": ready_paper["paper_id"], "question": "What dropout rate?"},
    )
    assert asked.status_code == 200, asked.text
    answer_id = asked.json()["answer_id"]
    assert client.get(f"/api/v1/answers/{answer_id}").status_code == 200

    other = _second_client(app)
    response = other.get(f"/api/v1/answers/{answer_id}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "answer_not_found"


def test_discovery_is_public_and_session_independent(app):
    client = _second_client(app)
    response = client.get("/api/v1/discovery/papers", params={"q": "attention"})
    assert response.status_code == 200, response.text
    assert response.json()["items"]
    # Discovery did not add anything to the library.
    assert _library_ids(client) == []


def test_legacy_null_session_papers_are_invisible(app, db, db_session, settings):
    legacy_id, _ = _seed_session_paper(db[1], settings)
    session = db[1]()
    try:
        legacy = session.scalar(select(Paper).where(Paper.session_id == legacy_id))
        legacy.session_id = None
        session.commit()
        legacy_paper_id = str(legacy.id)
    finally:
        session.close()

    client = _second_client(app)
    assert _library_ids(client) == []
    assert client.get(f"/api/v1/library/papers/{legacy_paper_id}").status_code == 404


# -- deletion -------------------------------------------------------------------


def test_delete_own_paper_cascades(client, ready_paper, bundle, db_session):
    asked = client.post(
        "/api/v1/ask",
        json={"paper_id": ready_paper["paper_id"], "question": "What dropout rate?"},
    )
    assert asked.status_code == 200, asked.text
    paper_id = uuid.UUID(ready_paper["paper_id"])

    response = client.delete(f"/api/v1/library/papers/{paper_id}")
    assert response.status_code == 204, response.text

    assert client.get(f"/api/v1/library/papers/{paper_id}").status_code == 404
    assert _library_ids(client) == []
    assert db_session.get(Paper, paper_id) is None
    for model, column in (
        (Document, Document.paper_id),
        (Chunk, Chunk.paper_id),
        (Query, Query.paper_id),
    ):
        count = db_session.scalar(
            select(func.count()).select_from(model).where(column == paper_id)
        )
        assert count == 0
    assert db_session.scalar(select(func.count()).select_from(Answer)) == 0
    assert db_session.scalar(select(func.count()).select_from(Citation)) == 0


def test_delete_other_sessions_paper_is_rejected_and_preserves_copy(
    client, app, ready_paper
):
    other = _second_client(app)
    response = other.delete(f"/api/v1/library/papers/{ready_paper['paper_id']}")
    assert response.status_code == 404
    # Owner's copy untouched.
    assert (
        client.get(f"/api/v1/library/papers/{ready_paper['paper_id']}").status_code
        == 200
    )


def test_delete_does_not_affect_other_sessions_copy_of_same_paper(app, db_session):
    client_a = _second_client(app)
    client_b = _second_client(app)
    added_a = _add(client_a)
    added_b = _add(client_b)

    assert (
        client_a.delete(f"/api/v1/library/papers/{added_a['paper_id']}").status_code
        == 204
    )
    assert _library_ids(client_a) == []
    assert _library_ids(client_b) == [added_b["paper_id"]]
    assert (
        client_b.get(f"/api/v1/library/papers/{added_b['paper_id']}").status_code == 200
    )
    assert db_session.get(Paper, uuid.UUID(added_b["paper_id"])) is not None


def test_delete_missing_paper_returns_404(client):
    response = client.delete(f"/api/v1/library/papers/{uuid.uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "paper_not_found"


def test_delete_rejected_while_ingestion_active(client, ready_paper):
    paper_id = uuid.UUID(ready_paper["paper_id"])
    assert INGESTION_REGISTRY.try_begin(paper_id)
    try:
        response = client.delete(f"/api/v1/library/papers/{paper_id}")
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "paper_processing"
    finally:
        INGESTION_REGISTRY.end(paper_id)

    # Once ingestion settles, deletion succeeds again.
    assert client.get(f"/api/v1/library/papers/{paper_id}").status_code == 200
    assert client.delete(f"/api/v1/library/papers/{paper_id}").status_code == 204


def test_delete_rejected_while_processing_status_recent(
    client, ready_paper, db_session
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "processing"
    paper.processing_started_at = datetime.now(UTC)
    db_session.commit()

    response = client.delete(f"/api/v1/library/papers/{paper.id}")
    assert response.status_code == 409


# -- cleanup --------------------------------------------------------------------


def test_cleanup_deletes_sessions_inactive_over_24h(app, db, settings):
    _, factory = db
    expired_id, expired_paper_id = _seed_session_paper(
        factory, settings, last_seen=datetime.now(UTC) - timedelta(hours=25)
    )
    fresh_id, _ = _seed_session_paper(
        factory, settings, last_seen=datetime.now(UTC) - timedelta(hours=1)
    )

    deleted = cleanup_expired_sessions(factory, ttl_hours=24.0)
    assert deleted == 1

    session = factory()
    try:
        assert session.get(ResearchSession, expired_id) is None
        assert session.get(Paper, expired_paper_id) is None
        assert session.get(ResearchSession, fresh_id) is not None
    finally:
        session.close()


def test_cleanup_uses_injected_now_for_boundary(db, settings):
    _, factory = db
    fixed_now = datetime.now(UTC)
    keep_id, _ = _seed_session_paper(
        factory, settings, last_seen=fixed_now - timedelta(hours=23)
    )
    _, stale_paper_id = _seed_session_paper(
        factory, settings, last_seen=fixed_now - timedelta(hours=25)
    )
    deleted = cleanup_expired_sessions(factory, now=fixed_now, ttl_hours=24.0)
    assert deleted == 1
    session = factory()
    try:
        assert session.get(ResearchSession, keep_id) is not None
        assert session.get(Paper, stale_paper_id) is None
    finally:
        session.close()


def test_cleanup_via_http_request_after_expiry(app, db, settings):
    _, factory = db
    expired_id, expired_paper_id = _seed_session_paper(
        factory, settings, last_seen=datetime.now(UTC) - timedelta(hours=30)
    )
    client = _second_client(app)
    assert _library_ids(client) == []

    session = factory()
    try:
        assert session.get(ResearchSession, expired_id) is None
        assert session.get(Paper, expired_paper_id) is None
    finally:
        session.close()


def test_cleanup_skips_session_with_active_ingestion(db, settings):
    _, factory = db
    session_id, paper_id = _seed_session_paper(
        factory,
        settings,
        last_seen=datetime.now(UTC) - timedelta(hours=25),
        status="processing",
    )
    assert INGESTION_REGISTRY.try_begin(paper_id)
    try:
        deleted = cleanup_expired_sessions(
            factory, ttl_hours=24.0, active_paper_ids=INGESTION_REGISTRY.active_ids()
        )
        assert deleted == 0
    finally:
        INGESTION_REGISTRY.end(paper_id)

    session = factory()
    try:
        assert session.get(ResearchSession, session_id) is not None
        assert session.get(Paper, paper_id) is not None
    finally:
        session.close()


def test_cleanup_deletes_stale_processing_session(db, settings):
    _, factory = db
    session_id, paper_id = _seed_session_paper(
        factory,
        settings,
        last_seen=datetime.now(UTC) - timedelta(hours=25),
        status="processing",
    )
    session = factory()
    try:
        paper = session.get(Paper, paper_id)
        paper.processing_started_at = datetime.now(UTC) - timedelta(hours=2)
        session.commit()
    finally:
        session.close()

    deleted = cleanup_expired_sessions(factory, ttl_hours=24.0)
    assert deleted == 1
    session = factory()
    try:
        assert session.get(ResearchSession, session_id) is None
    finally:
        session.close()


def test_cleanup_does_not_touch_legacy_rows(db, settings):
    _, factory = db
    legacy_session_id, legacy_paper_id = _seed_session_paper(
        factory, settings, last_seen=datetime.now(UTC) - timedelta(hours=50)
    )
    session = factory()
    try:
        paper = session.get(Paper, legacy_paper_id)
        paper.session_id = None
        child = session.scalar(select(Document).where(Document.paper_id == paper.id))
        child.session_id = None
        session.commit()
    finally:
        session.close()

    cleanup_expired_sessions(factory, ttl_hours=24.0)
    session = factory()
    try:
        # The (now empty) expired session row is gone; the legacy,
        # session-less paper is left untouched for operators to purge.
        assert session.get(ResearchSession, legacy_session_id) is None
        assert session.get(Paper, legacy_paper_id) is not None
    finally:
        session.close()


# -- fail-closed session dependency (H1) --------------------------------------


def test_missing_session_state_fails_closed():
    for state in (SimpleNamespace(), SimpleNamespace(research_session_id=None)):
        request = SimpleNamespace(state=state)
        with pytest.raises(AppError) as excinfo:
            get_research_session_id(request)
        assert excinfo.value.status_code == 500
        assert excinfo.value.code == "session_not_established"


def test_present_session_state_is_returned():
    session_id = uuid.uuid4()
    request = SimpleNamespace(state=SimpleNamespace(research_session_id=session_id))
    assert get_research_session_id(request) == session_id


def test_scoped_routes_covered_by_session_middleware(app, settings):
    assert any(entry.cls is SessionMiddleware for entry in app.user_middleware), (
        "SessionMiddleware must be mounted"
    )
    middleware = SessionMiddleware(app, session_factory=lambda: None, settings=settings)
    for method, path in (
        ("GET", "/api/v1/library/papers"),
        ("POST", "/api/v1/library/papers"),
        ("DELETE", "/api/v1/library/papers/abc"),
        ("POST", "/api/v1/search"),
        ("POST", "/api/v1/ask"),
        ("GET", "/api/v1/answers/abc"),
    ):
        assert middleware.should_establish_for_path(method, path), path
    # Public discovery and health probes establish nothing.
    assert not middleware.should_establish_for_path("GET", "/api/v1/discovery/papers")
    assert not middleware.should_establish_for_path("GET", "/api/v1/health")
    assert not middleware.should_establish_for_path("OPTIONS", "/api/v1/library/papers")


def test_bypassing_session_cannot_expose_legacy_records(app, db, settings):
    # A legacy NULL-session paper seeded directly is invisible to a normal
    # session client, and the fail-closed dependency refuses requests that
    # arrive without middleware state instead of falling back to NULL scope.
    _, factory = db
    _seed_session_paper(factory, settings)
    session = factory()
    try:
        legacy = session.scalar(select(Paper).order_by(Paper.created_at).limit(1))
        legacy.session_id = None
        session.commit()
        legacy_id = str(legacy.id)
    finally:
        session.close()
    client = _second_client(app)
    assert client.get(f"/api/v1/library/papers/{legacy_id}").status_code == 404
    search = client.post(
        "/api/v1/search", json={"paper_id": legacy_id, "query": "dropout"}
    )
    assert search.status_code == 404


# -- session minting scope (M3) ------------------------------------------------


def test_discovery_does_not_create_session(app, db):
    _, factory = db
    client = _second_client(app)
    response = client.get("/api/v1/discovery/papers", params={"q": "attention"})
    assert response.status_code == 200, response.text

    session = factory()
    try:
        count = session.scalar(select(func.count()).select_from(ResearchSession))
    finally:
        session.close()
    assert count == 0

    # A scoped call establishes the session (frontend bootstrap path).
    assert _library_ids(client) == []
    session = factory()
    try:
        count = session.scalar(select(func.count()).select_from(ResearchSession))
    finally:
        session.close()
    assert count == 1


# -- cleanup throttling (M2) ---------------------------------------------------


def test_cleanup_sweep_is_throttled(app, settings, bundle, db):
    _, factory = db
    throttled = settings.model_copy(update={"session_cleanup_interval_seconds": 60.0})
    throttled_app = create_app(
        settings=throttled,
        services=bundle.app_services(),
        session_factory=factory,
    )
    client = TestClient(throttled_app)

    expired_id, _ = _seed_session_paper(
        factory, settings, last_seen=datetime.now(UTC) - timedelta(hours=30)
    )
    assert _library_ids(client) == []  # first request sweeps
    session = factory()
    try:
        assert session.get(ResearchSession, expired_id) is None
    finally:
        session.close()

    second_id, _ = _seed_session_paper(
        factory, settings, last_seen=datetime.now(UTC) - timedelta(hours=30)
    )
    assert _library_ids(client) == []  # within interval: no sweep
    session = factory()
    try:
        assert session.get(ResearchSession, second_id) is not None
    finally:
        session.close()


# -- cookie configuration (M4) -------------------------------------------------


def test_cookie_config_rejects_none_without_secure():
    with pytest.raises(ValidationError):
        Settings(
            database_url="sqlite://",
            session_cookie_secure=False,
            session_cookie_samesite="none",
        )


def test_cookie_config_derivation_matrix():
    local = Settings(database_url="sqlite://", cors_origins=["http://localhost:5173"])
    assert local.session_cookie_secure_effective is False
    assert local.session_cookie_samesite_effective == "lax"

    pages = Settings(database_url="sqlite://", cors_origins=["https://trail.pages.dev"])
    assert pages.session_cookie_secure_effective is True
    assert pages.session_cookie_samesite_effective == "none"

    prod = Settings(
        database_url="sqlite://",
        environment="production",
        cors_origins=["http://localhost:5173"],
    )
    assert prod.session_cookie_secure_effective is True

    upper = Settings(
        database_url="sqlite://",
        cors_origins=["http://localhost:5173"],
        session_cookie_samesite="NONE",
    )
    assert upper.session_cookie_samesite_effective == "none"


def test_https_session_cookie_persists(app, settings, bundle, db):
    _, factory = db
    prod_settings = settings.model_copy(
        update={
            "environment": "production",
            "session_cookie_secure": True,
            "session_cookie_samesite": "none",
            "cors_origins": ["https://example.pages.dev"],
        }
    )
    prod_app = create_app(
        settings=prod_settings, services=bundle.app_services(), session_factory=factory
    )
    client = TestClient(prod_app, base_url="https://testserver")
    added = _add(client)
    token = client.cookies.get("trail_session")
    assert token
    assert _library_ids(client) == [added["paper_id"]]
    assert client.cookies.get("trail_session") == token


# -- forged cookies / sliding renewal / boundary -------------------------------


def test_forged_cookie_rotates_to_fresh_session(app):
    client = _second_client(app)
    response = client.get(
        "/api/v1/library/papers",
        headers={"Cookie": "trail_session=forged-token-value"},
    )
    assert response.status_code == 200
    assert response.json()["items"] == []
    set_cookie = response.headers.get("set-cookie", "")
    assert "trail_session=" in set_cookie
    assert "forged-token-value" not in set_cookie


def test_sliding_renewal_extends_session(app, db):
    _, factory = db
    client = _second_client(app)
    added = _add(client)
    token = client.cookies.get("trail_session")
    session_id = _session_id_for(client, factory)

    session = factory()
    try:
        row = session.get(ResearchSession, session_id)
        row.last_seen_at = datetime.now(UTC) - timedelta(hours=23)
        session.commit()
    finally:
        session.close()

    assert _library_ids(client) == [added["paper_id"]]
    assert client.cookies.get("trail_session") == token
    session = factory()
    try:
        row = session.get(ResearchSession, session_id)
        last_seen = row.last_seen_at
        if last_seen.tzinfo is None:
            last_seen = last_seen.replace(tzinfo=UTC)
        assert (datetime.now(UTC) - last_seen) < timedelta(seconds=60)
    finally:
        session.close()


def test_exact_ttl_boundary(db, settings):
    _, factory = db
    fixed_now = datetime.now(UTC)
    expired_id, _ = _seed_session_paper(
        factory, settings, last_seen=fixed_now - timedelta(hours=24)
    )
    kept_id, _ = _seed_session_paper(
        factory,
        settings,
        last_seen=fixed_now - timedelta(hours=24) + timedelta(seconds=1),
    )
    deleted = cleanup_expired_sessions(factory, now=fixed_now, ttl_hours=24.0)
    assert deleted == 1
    session = factory()
    try:
        assert session.get(ResearchSession, expired_id) is None
        assert session.get(ResearchSession, kept_id) is not None
    finally:
        session.close()


# -- stored PDF deletion guards (M1) -------------------------------------------


def _point_document_at(db_session, paper_id, path):
    document = db_session.scalar(select(Document).where(Document.paper_id == paper_id))
    assert document is not None
    document.storage_path = str(path)
    db_session.commit()


def test_delete_removes_sole_copy_pdf(client, ready_paper, db_session, tmp_path):
    pdf = tmp_path / "2401.00001.pdf"
    pdf.write_bytes(b"%PDF-fake")
    paper_id = uuid.UUID(ready_paper["paper_id"])
    _point_document_at(db_session, paper_id, pdf)

    assert client.delete(f"/api/v1/library/papers/{paper_id}").status_code == 204
    assert not pdf.exists()


def test_delete_keeps_shared_copy_pdf_until_last_copy(app, db_session, tmp_path):
    pdf = tmp_path / "2401.00001.pdf"
    pdf.write_bytes(b"%PDF-fake")
    client_a = _second_client(app)
    client_b = _second_client(app)
    added_a = _add(client_a)
    added_b = _add(client_b)
    _point_document_at(db_session, uuid.UUID(added_a["paper_id"]), pdf)
    _point_document_at(db_session, uuid.UUID(added_b["paper_id"]), pdf)

    assert (
        client_a.delete(f"/api/v1/library/papers/{added_a['paper_id']}").status_code
        == 204
    )
    assert pdf.exists()
    assert (
        client_b.delete(f"/api/v1/library/papers/{added_b['paper_id']}").status_code
        == 204
    )
    assert not pdf.exists()


def test_delete_keeps_pdf_while_other_session_ingestion_in_flight(
    client, ready_paper, db_session, settings, tmp_path
):
    pdf = tmp_path / "2401.00001.pdf"
    pdf.write_bytes(b"%PDF-fake")
    paper_id = uuid.UUID(ready_paper["paper_id"])
    _point_document_at(db_session, paper_id, pdf)

    # Another session's in-flight copy: paper row exists (committed before
    # download) but no document row yet.
    other_session = ResearchSession(
        token_hash=hash_session_token(uuid.uuid4().hex),
        created_at=datetime.now(UTC),
        last_seen_at=datetime.now(UTC),
    )
    db_session.add(other_session)
    db_session.flush()
    db_session.add(
        Paper(
            id=uuid.uuid4(),
            session_id=other_session.id,
            source="arxiv",
            external_id="2401.00001",
            title="In-flight copy",
            authors=[],
            pdf_url="https://arxiv.org/pdf/2401.00001",
            status="processing",
            index_version=settings.index_version,
            processing_started_at=datetime.now(UTC),
        )
    )
    db_session.commit()

    assert client.delete(f"/api/v1/library/papers/{paper_id}").status_code == 204
    assert pdf.exists()


def test_delete_processing_without_start_timestamp_is_rejected(
    client, ready_paper, db_session
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "processing"
    paper.processing_started_at = None
    db_session.commit()

    response = client.delete(f"/api/v1/library/papers/{paper.id}")
    assert response.status_code == 409


# -- ask/delete race (M7) --------------------------------------------------------


def test_ask_returns_409_when_persist_hits_deleted_paper(
    client, ready_paper, db_session, monkeypatch
):
    def raising_persist(self, *args, **kwargs):
        raise IntegrityError("INSERT", {}, Exception("foreign key violation"))

    monkeypatch.setattr(QAService, "_persist_answer", raising_persist)
    response = client.post(
        "/api/v1/ask",
        json={"paper_id": ready_paper["paper_id"], "question": "What dropout rate?"},
    )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "paper_deleted"
    # Rollback left no orphaned query/answer rows for the paper.
    count = db_session.scalar(
        select(func.count())
        .select_from(Query)
        .where(Query.paper_id == uuid.UUID(ready_paper["paper_id"]))
    )
    assert count == 0
