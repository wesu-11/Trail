from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from app.interfaces import IngestionError
from app.models import Chunk, Document, Paper
from app.services.library_service import LibraryService
from tests.conftest import wait_for_paper


def _post_and_settle(client, payload):
    """POST a paper, then poll until the background job settles.

    Returns ``(post_response, settled_detail)``; for a synchronously reused
    ready paper the POST body already is the settled state.
    """

    response = client.post("/api/v1/library/papers", json=payload)
    assert response.status_code in (200, 202), response.text
    body = response.json()
    if response.status_code == 200:
        return response, body
    return response, wait_for_paper(client, body["paper_id"])


def test_add_paper_processes_and_persists(client, bundle, db_session, settings):
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    # Prompt 202 with a durable job; ingestion completes in the background.
    assert response.status_code == 202, response.text
    accepted = response.json()
    assert accepted["status"] == "queued"
    assert accepted["job_id"] is not None

    body = wait_for_paper(client, accepted["paper_id"])
    assert body["status"] == "ready"
    assert body["chunk_count"] == 2
    assert len(body["references"]) == 2
    assert body["document"] is not None
    assert body["document"]["document_id"] is not None
    assert body["error"] is None
    assert body["job"]["job_id"] == accepted["job_id"]
    assert body["job"]["processing_time_ms"] == 250
    assert len(bundle.ingestion.calls) == 1

    paper_id = uuid.UUID(body["paper_id"])
    stored = db_session.get(Paper, paper_id)
    assert stored is not None
    assert stored.status == "ready"
    assert stored.index_version == settings.index_version


def test_add_existing_ready_paper_is_reused(client, ready_paper, bundle, db_session):
    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["reused"] is True
    assert body["chunk_count"] == 2
    assert len(bundle.ingestion.calls) == 1


def test_add_unknown_paper_returns_404(client):
    response = client.post("/api/v1/library/papers", json={"external_id": "9999.99999"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "paper_not_found"


def test_add_while_processing_without_job_recovers(
    client, ready_paper, bundle, db_session
):
    # A processing row with no active job is orphaned (e.g. left by a
    # pre-queue worker): re-adding enqueues a recovery job instead of 409.
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "processing"
    paper.processing_started_at = datetime.now(UTC)
    db_session.commit()

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "queued"

    settled = wait_for_paper(client, ready_paper["paper_id"])
    assert settled["status"] == "ready"
    assert len(bundle.ingestion.calls) == 2


def test_failed_ingestion_returns_failed_and_can_retry(client, bundle, db_session):
    bundle.ingestion.error = IngestionError("boom", code="extraction_failed")
    response, body = _post_and_settle(client, {"external_id": "2401.00001"})
    assert response.status_code == 202
    assert body["status"] == "failed"
    assert body["error"] == "extraction_failed: boom"
    assert body["chunk_count"] == 0

    paper_id = uuid.UUID(body["paper_id"])
    db_session.expire_all()
    stored = db_session.get(Paper, paper_id)
    assert stored is not None
    assert stored.status == "failed"

    bundle.ingestion.error = None
    retry, retry_body = _post_and_settle(client, {"external_id": "2401.00001"})
    assert retry.status_code == 202
    assert retry_body["status"] == "ready"
    assert retry_body["chunk_count"] == 2
    assert retry_body["paper_id"] == body["paper_id"]
    assert len(bundle.ingestion.calls) == 2


def test_empty_extraction_marks_paper_failed(client, bundle):
    bundle.ingestion.chunk_count = 0
    _response, body = _post_and_settle(client, {"external_id": "2401.00001"})
    assert body["status"] == "failed"
    assert body["chunk_count"] == 0
    assert body["error"].startswith("no_extractable_text")


def test_list_and_get_paper(client, ready_paper):
    listing = client.get("/api/v1/library/papers")
    assert listing.status_code == 200
    items = listing.json()["items"]
    assert len(items) == 1
    assert items[0]["paper_id"] == ready_paper["paper_id"]
    assert items[0]["chunk_count"] == 2
    assert items[0]["references_count"] == 2

    detail = client.get(f"/api/v1/library/papers/{ready_paper['paper_id']}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["title"] == "Example Paper"
    assert body["status"] == "ready"
    assert body["document"]["page_count"] == 8
    assert "storage_path" not in body["document"]
    assert body["references"] == ["Reference one", "Reference two"]


def test_get_missing_paper_returns_404(client):
    missing = uuid.uuid4()
    response = client.get(f"/api/v1/library/papers/{missing}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "paper_not_found"


def test_add_paper_normalizes_url_and_reuses(client, bundle, db_session):
    _response, body = _post_and_settle(
        client, {"external_id": "https://arxiv.org/pdf/2401.00001v2.pdf"}
    )
    assert body["status"] == "ready"
    assert bundle.discovery.get_calls == ["2401.00001"]

    db_session.expire_all()
    paper = db_session.get(Paper, uuid.UUID(body["paper_id"]))
    assert paper.external_id == "2401.00001"

    again = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert again.status_code == 200
    assert again.json()["reused"] is True
    assert len(bundle.ingestion.calls) == 1


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("index_version", "other-index", "index_version_mismatch"),
        ("embedding_model", "other-model", "embedding_model_mismatch"),
        ("embedding_revision", "rev-9", "embedding_revision_mismatch"),
        ("embedding_dim", 128, "embedding_dimension_mismatch"),
        (
            "embedding_normalized",
            False,
            "embedding_normalization_mismatch",
        ),
        ("chunking_version", "v99", "chunking_version_mismatch"),
    ],
)
def test_ingestion_metadata_mismatch_marks_failed(
    client, bundle, db_session, field, value, code
):
    bundle.ingestion.metadata[field] = value
    _response, body = _post_and_settle(client, {"external_id": "2401.00001"})
    assert body["status"] == "failed"
    assert body["error"].startswith(f"{code}:")
    assert body["chunk_count"] == 0

    db_session.expire_all()
    stored = db_session.get(Paper, uuid.UUID(body["paper_id"]))
    assert stored.status == "failed"


def test_get_paper_does_not_expose_storage_path(client, ready_paper):
    detail = client.get(f"/api/v1/library/papers/{ready_paper['paper_id']}")
    assert detail.status_code == 200
    assert "storage_path" not in detail.json()["document"]


def test_add_ready_paper_with_stale_index_returns_422(
    client, ready_paper, bundle, db_session
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.index_version = "other-index"
    db_session.commit()

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "index_version_mismatch"
    assert error["details"]["paper_id"] == ready_paper["paper_id"]
    assert len(bundle.ingestion.calls) == 1


def test_pinned_index_version_override_reuses_paper_despite_chunking_change(
    client, ready_paper, settings, bundle, db_session
):
    # Simulate a paper indexed before a chunking change, with the operator
    # pinning index_version to that paper's version. The pin wins over the
    # derived (v4) version: the ready paper is reused without re-ingestion
    # even though settings.chunking_version no longer matches the paper's
    # chunking, and search still serves it. This is the documented footgun:
    # changing chunking_version alone does not invalidate pinned indexes.
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.index_version = "pinned-v2"
    db_session.commit()
    settings.index_version_override = "pinned-v2"
    assert settings.chunking_version == "v4"

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 200, response.text
    assert response.json()["reused"] is True
    assert len(bundle.ingestion.calls) == 1

    search = client.post(
        "/api/v1/search",
        json={
            "paper_id": ready_paper["paper_id"],
            "query": "dropout rate",
            "limit": 1,
        },
    )
    assert search.status_code == 200, search.text


def test_changing_index_version_override_invalidates_paper(
    client, ready_paper, settings, bundle
):
    # Rotating (or newly pinning) the override is what invalidates: the
    # derived v4 paper no longer matches the pinned current version.
    settings.index_version_override = "pinned-other"

    response = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "index_version_mismatch"
    assert len(bundle.ingestion.calls) == 1


def test_reprocessing_unchanged_content_reuses_ids_and_answers(
    client, ready_paper, bundle, db_session
):
    asked = client.post(
        "/api/v1/ask",
        json={
            "paper_id": ready_paper["paper_id"],
            "question": "What dropout rate was used?",
        },
    )
    assert asked.status_code == 200
    answer_id = asked.json()["answer_id"]

    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "failed"
    db_session.commit()
    original_chunk_ids = db_session.scalars(
        select(Chunk.id).where(Chunk.paper_id == paper.id)
    ).all()

    _response, body = _post_and_settle(client, {"external_id": "2401.00001"})
    assert body["status"] == "ready"
    assert body["document"]["document_id"] == ready_paper["document_id"]

    db_session.expire_all()
    document = db_session.scalar(select(Document).where(Document.paper_id == paper.id))
    assert document.id == uuid.UUID(ready_paper["document_id"])
    current_chunk_ids = db_session.scalars(
        select(Chunk.id).where(Chunk.paper_id == paper.id)
    ).all()
    assert set(current_chunk_ids) == set(original_chunk_ids)

    stored = client.get(f"/api/v1/answers/{answer_id}")
    assert stored.status_code == 200
    assert stored.json()["verification_status"] == "verified"


def test_failed_reprocessing_preserves_existing_document_and_answer(
    client, ready_paper, bundle, db_session
):
    asked = client.post(
        "/api/v1/ask",
        json={
            "paper_id": ready_paper["paper_id"],
            "question": "What dropout rate was used?",
        },
    )
    assert asked.status_code == 200
    answer_id = asked.json()["answer_id"]

    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "failed"
    bundle.ingestion.error = IngestionError("boom", code="extraction_failed")
    db_session.commit()

    _response, body = _post_and_settle(client, {"external_id": "2401.00001"})
    assert body["status"] == "failed"
    assert body["document"]["document_id"] == ready_paper["document_id"]
    assert body["chunk_count"] == 2

    db_session.expire_all()
    document = db_session.scalar(select(Document).where(Document.paper_id == paper.id))
    assert document is not None
    assert document.id == uuid.UUID(ready_paper["document_id"])
    stored = client.get(f"/api/v1/answers/{answer_id}")
    assert stored.json()["verification_status"] == "verified"


def test_duplicate_chunk_indices_are_rejected_before_persistence(
    client, bundle, db_session
):
    bundle.ingestion.duplicate_chunk_index = True

    _response, body = _post_and_settle(client, {"external_id": "2401.00001"})
    assert body["status"] == "failed"
    assert body["error"].startswith("duplicate_chunk_index:")
    assert body["chunk_count"] == 0
    assert db_session.scalar(select(Document)) is None


def test_get_paper_exposes_parser_metadata_and_warnings(client, bundle):
    bundle.ingestion.parser_name = "pymupdf"
    bundle.ingestion.parser_version = "1.24"
    bundle.ingestion.warnings = ["toc_missing"]

    _added, settled = _post_and_settle(client, {"external_id": "2401.00001"})
    assert settled["status"] == "ready"
    detail = client.get(f"/api/v1/library/papers/{settled['paper_id']}")
    assert detail.status_code == 200
    document = detail.json()["document"]
    assert document["parser_name"] == "pymupdf"
    assert document["parser_version"] == "1.24"
    assert document["warnings"] == ["toc_missing"]
    assert "storage_path" not in document


def test_persistence_failure_rolls_back_replacement(
    client, ready_paper, bundle, db_session, monkeypatch
):
    asked = client.post(
        "/api/v1/ask",
        json={
            "paper_id": ready_paper["paper_id"],
            "question": "What dropout rate was used?",
        },
    )
    assert asked.status_code == 200
    answer_id = asked.json()["answer_id"]
    original_chunk_ids = db_session.scalars(
        select(Chunk.id).where(Chunk.paper_id == uuid.UUID(ready_paper["paper_id"]))
    ).all()

    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "failed"
    bundle.ingestion.content_hash = "b" * 64
    db_session.commit()

    def fail_persistence(self, document, paper, draft, result):
        raise RuntimeError("persistence boom")

    monkeypatch.setattr(LibraryService, "_new_chunk", fail_persistence)

    # Persistence failures are retryable job failures: after the attempt
    # budget is exhausted the paper settles as failed (never a 500 here,
    # and the previous document survives every rolled-back attempt).
    _response, settled = _post_and_settle(client, {"external_id": "2401.00001"})
    assert settled["status"] == "failed"
    assert settled["error"].startswith("persistence_failed:")

    db_session.expire_all()
    document = db_session.scalar(select(Document).where(Document.paper_id == paper.id))
    assert document is not None
    assert document.id == uuid.UUID(ready_paper["document_id"])
    current_chunk_ids = db_session.scalars(
        select(Chunk.id).where(Chunk.paper_id == paper.id)
    ).all()
    assert set(current_chunk_ids) == set(original_chunk_ids)

    stored = client.get(f"/api/v1/answers/{answer_id}")
    assert stored.status_code == 200
    assert stored.json()["verification_status"] == "verified"


def test_document_and_chunks_share_embedding_metadata(client, bundle, db_session):
    _response, settled = _post_and_settle(client, {"external_id": "2401.00001"})
    assert settled["status"] == "ready"
    paper_id = uuid.UUID(settled["paper_id"])

    db_session.expire_all()
    document = db_session.scalar(select(Document).where(Document.paper_id == paper_id))
    chunks = db_session.scalars(select(Chunk).where(Chunk.paper_id == paper_id)).all()
    assert document is not None
    assert len(chunks) == 2
    for chunk in chunks:
        assert chunk.embedding_model == document.embedding_model
        assert chunk.embedding_revision == document.embedding_revision
        assert chunk.embedding_dim == document.embedding_dim
        assert chunk.embedding_normalized == document.embedding_normalized
        assert chunk.index_version == document.index_version
        assert chunk.chunking_version == document.chunking_version


def test_discovery_runs_without_holding_a_row_lock(client, bundle):
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    statements = []

    def record(state):
        statements.append(state.statement)

    def locked_so_far():
        return [
            statement
            for statement in statements
            if getattr(statement, "_for_update_arg", None) is not None
        ]

    locks_when_discovery_ran = []
    original = bundle.discovery.get_paper

    def get_paper(external_id):
        locks_when_discovery_ran.append(locked_so_far())
        return original(external_id)

    bundle.discovery.get_paper = get_paper
    event.listen(Session, "do_orm_execute", record)
    try:
        response = client.post(
            "/api/v1/library/papers", json={"external_id": "2401.00001"}
        )
    finally:
        event.remove(Session, "do_orm_execute", record)

    assert response.status_code == 202, response.text
    assert locks_when_discovery_ran == [[]]
    wait_for_paper(client, response.json()["paper_id"])


def test_locked_query_refreshes_state_changed_by_another_session(
    tmp_path, bundle, settings
):
    """Regression: the post-lock check must see committed changes from another session.

    ``session_a`` loaded the paper before ``session_b`` claimed it.  The plain
    and locked selects both hit the identity map, so without
    ``populate_existing`` the service would see the stale ``failed`` status and
    start a second ingestion for a paper that is already being processed.
    """

    from app.db import Base, create_engine_and_session_factory

    engine, factory = create_engine_and_session_factory(
        f"sqlite:///{tmp_path / 'concurrent.db'}"
    )
    Base.metadata.create_all(engine)
    try:
        paper_id = uuid.uuid4()
        session_a = factory()
        session_a.add(
            Paper(
                id=paper_id,
                source="arxiv",
                external_id="2401.00001",
                title="Example Paper",
                authors=[],
                pdf_url="https://arxiv.org/pdf/2401.00001",
                status="failed",
                index_version=settings.index_version,
            )
        )
        session_a.commit()
        loaded = session_a.get(Paper, paper_id)
        assert loaded.status == "failed"
        session_a.commit()  # end the read transaction, keep the identity map

        session_b = factory()
        claimed = session_b.get(Paper, paper_id)
        claimed.status = "processing"
        claimed.processing_started_at = datetime.now(UTC)
        session_b.commit()
        session_b.close()

        # The identity-mapped object in session A is still stale...
        assert loaded.status == "failed"

        # The locked re-check must see session B's processing row: with no
        # active job it is orphaned work, so exactly one recovery job is
        # enqueued (not a second concurrent ingestion of a claimed paper).
        import time

        response = LibraryService(session_a, bundle.app_services(), settings).add_paper(
            "2401.00001"
        )
        assert response.status == "queued"
        assert response.job_id is not None
        deadline = time.monotonic() + 10
        db_session = factory()
        try:
            while time.monotonic() < deadline:
                db_session.expire_all()
                if db_session.get(Paper, paper_id).status == "ready":
                    break
                time.sleep(0.02)
            else:  # pragma: no cover - convergence guard
                raise AssertionError("paper did not settle to ready")
        finally:
            db_session.close()
        assert len(bundle.ingestion.calls) == 1
        session_a.close()
    finally:
        engine.dispose()


def test_insert_race_reuses_already_processed_paper(tmp_path, bundle, settings):
    """A losing insert race returns the winner's finished paper, not a 409."""

    from app.db import Base, create_engine_and_session_factory
    from app.services.library_service import LibraryService

    engine, factory = create_engine_and_session_factory(
        f"sqlite:///{tmp_path / 'insert_race.db'}"
    )
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.exec_driver_sql("PRAGMA journal_mode=WAL")
    session_a = factory()
    original = bundle.discovery.get_paper

    def racing_get_paper(external_id):
        # Another request completes the paper between our miss and our insert.
        session_b = factory()
        try:
            session_b.add(
                Paper(
                    id=uuid.uuid4(),
                    source="arxiv",
                    external_id=external_id,
                    title="Example Paper",
                    authors=[],
                    pdf_url="https://arxiv.org/pdf/2401.00001",
                    status="ready",
                    index_version=settings.index_version,
                )
            )
            session_b.commit()
        finally:
            session_b.close()
        return original(external_id)

    bundle.discovery.get_paper = racing_get_paper
    try:
        response = LibraryService(session_a, bundle.app_services(), settings).add_paper(
            "2401.00001"
        )
        assert response.status == "ready"
        assert response.reused is True
        assert len(bundle.ingestion.calls) == 0
    finally:
        session_a.close()
        engine.dispose()


def test_reprocessing_with_an_outdated_parser_version_replaces_the_document(
    client, ready_paper, bundle, db_session
):
    asked = client.post(
        "/api/v1/ask",
        json={
            "paper_id": ready_paper["paper_id"],
            "question": "What dropout rate was used?",
        },
    )
    assert asked.status_code == 200
    answer_id = asked.json()["answer_id"]

    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    document = db_session.scalar(select(Document).where(Document.paper_id == paper.id))
    document.parser_version = "old-parser"
    paper.status = "failed"
    db_session.commit()

    _response, body = _post_and_settle(client, {"external_id": "2401.00001"})
    assert body["status"] == "ready"
    # The stale document is not reused: a new one is created.
    assert body["document"]["document_id"] != ready_paper["document_id"]

    db_session.expire_all()
    stored = db_session.scalar(select(Document).where(Document.paper_id == paper.id))
    assert stored.parser_version == bundle.ingestion.parser_version

    stored_answer = client.get(f"/api/v1/answers/{answer_id}").json()
    assert stored_answer["verification_status"] == "failed"
    assert "answer_stale" in stored_answer["warnings"]


# -- force reprocessing ----------------------------------------------------


def test_force_false_keeps_the_reuse_behavior(client, ready_paper, bundle):
    response = client.post(
        "/api/v1/library/papers",
        json={"external_id": "2401.00001", "force": False},
    )
    assert response.status_code == 200
    assert response.json()["reused"] is True
    assert len(bundle.ingestion.calls) == 1


def test_force_reprocesses_a_ready_paper_in_place(
    client, ready_paper, bundle, db_session
):
    response, body = _post_and_settle(
        client, {"external_id": "2401.00001", "force": True}
    )
    assert response.status_code == 202, response.text
    assert body["status"] == "ready"
    assert body["paper_id"] == ready_paper["paper_id"]
    assert len(bundle.ingestion.calls) == 2

    # Paper identity is preserved and no duplicate records are created.
    assert db_session.query(Paper).count() == 1
    assert db_session.query(Document).count() == 1


def test_force_with_new_parser_version_replaces_document_and_stales_answers(
    client, ready_paper, bundle, db_session
):
    asked = client.post(
        "/api/v1/ask",
        json={
            "paper_id": ready_paper["paper_id"],
            "question": "What dropout rate was used?",
        },
    )
    assert asked.status_code == 200
    answer_id = asked.json()["answer_id"]
    old_chunk_ids = set(
        db_session.scalars(
            select(Chunk.id).where(Chunk.paper_id == uuid.UUID(ready_paper["paper_id"]))
        ).all()
    )

    bundle.ingestion.parser_version = "2.0"
    _response, body = _post_and_settle(
        client, {"external_id": "2401.00001", "force": True}
    )
    assert body["status"] == "ready"
    assert body["paper_id"] == ready_paper["paper_id"]
    assert body["document"]["document_id"] != ready_paper["document_id"]

    db_session.expire_all()
    new_chunk_ids = set(
        db_session.scalars(
            select(Chunk.id).where(Chunk.paper_id == uuid.UUID(ready_paper["paper_id"]))
        ).all()
    )
    assert new_chunk_ids and new_chunk_ids.isdisjoint(old_chunk_ids)

    stored = client.get(f"/api/v1/answers/{answer_id}").json()
    assert stored["verification_status"] == "failed"
    assert stored["citations"] == []
    assert "answer_stale" in stored["warnings"]


def test_forced_failure_preserves_previous_document_chunks_and_answer(
    client, ready_paper, bundle, db_session
):
    asked = client.post(
        "/api/v1/ask",
        json={
            "paper_id": ready_paper["paper_id"],
            "question": "What dropout rate was used?",
        },
    )
    assert asked.status_code == 200
    answer_id = asked.json()["answer_id"]
    old_chunk_ids = set(
        db_session.scalars(
            select(Chunk.id).where(Chunk.paper_id == uuid.UUID(ready_paper["paper_id"]))
        ).all()
    )

    bundle.ingestion.error = IngestionError("boom", code="extraction_failed")
    _response, body = _post_and_settle(
        client, {"external_id": "2401.00001", "force": True}
    )
    assert body["status"] == "failed"
    assert body["paper_id"] == ready_paper["paper_id"]

    db_session.expire_all()
    document = db_session.scalar(
        select(Document).where(Document.paper_id == uuid.UUID(ready_paper["paper_id"]))
    )
    assert document is not None
    assert document.id == uuid.UUID(ready_paper["document_id"])
    current_chunk_ids = set(
        db_session.scalars(
            select(Chunk.id).where(Chunk.paper_id == uuid.UUID(ready_paper["paper_id"]))
        ).all()
    )
    assert current_chunk_ids == old_chunk_ids

    stored = client.get(f"/api/v1/answers/{answer_id}").json()
    assert stored["verification_status"] == "verified"


def test_force_rebuilds_a_ready_paper_with_a_stale_index_version(
    client, ready_paper, bundle, db_session, settings
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.index_version = "other-index"
    db_session.commit()

    refused = client.post("/api/v1/library/papers", json={"external_id": "2401.00001"})
    assert refused.status_code == 422

    _forced, settled = _post_and_settle(
        client, {"external_id": "2401.00001", "force": True}
    )
    assert settled["status"] == "ready"
    db_session.expire_all()
    assert (
        db_session.get(Paper, uuid.UUID(ready_paper["paper_id"])).index_version
        == settings.index_version
    )


def test_force_while_processing_without_job_recovers(
    client, ready_paper, bundle, db_session
):
    # Orphaned processing (no active job) is recoverable even with force;
    # the 409 case is a forced re-ingest while a job is actually active
    # (covered by the ingestion-job tests).
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    paper.status = "processing"
    paper.processing_started_at = datetime.now(UTC)
    db_session.commit()

    _response, settled = _post_and_settle(
        client, {"external_id": "2401.00001", "force": True}
    )
    assert settled["status"] == "ready"
    assert len(bundle.ingestion.calls) == 2
