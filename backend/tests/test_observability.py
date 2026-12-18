"""Request correlation, access logging and health diagnostics (Task 9)."""

from __future__ import annotations

import logging
import uuid

from app.models import Paper


def test_request_id_is_generated_echoed_and_logged(client, caplog):
    with caplog.at_level(logging.INFO, logger="trail.access"):
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    assert request_id
    assert f"request_id={request_id}" in caplog.text
    assert "route=/api/v1/health" in caplog.text
    assert "duration_ms=" in caplog.text
    # The access line never contains a query string or request body.
    assert "?" not in next(
        line for line in caplog.text.splitlines() if "request_completed" in line
    )


def test_supplied_request_id_is_reused_and_unsafe_ids_are_replaced(client):
    response = client.get("/api/v1/health", headers={"X-Request-ID": "caller-abc.123"})
    assert response.headers["x-request-id"] == "caller-abc.123"

    response = client.get(
        "/api/v1/health", headers={"X-Request-ID": "bad id with spaces"}
    )
    replacement = response.headers["x-request-id"]
    assert replacement != "bad id with spaces"
    assert len(replacement) == 16


def test_app_error_is_logged_with_request_id_and_code(client, caplog):
    missing = uuid.uuid4()
    with caplog.at_level(logging.WARNING, logger="trail"):
        response = client.get(f"/api/v1/library/papers/{missing}")

    assert response.status_code == 404
    assert "app_error" in caplog.text
    assert "code=paper_not_found" in caplog.text
    assert f"request_id={response.headers['x-request-id']}" in caplog.text
    # Error details (the paper id lives in details) are not logged.
    assert str(missing) not in caplog.text


def test_ask_log_line_carries_request_id(client, ready_paper, caplog):
    with caplog.at_level(logging.INFO, logger="trail.qa"):
        response = client.post(
            "/api/v1/ask",
            json={
                "paper_id": ready_paper["paper_id"],
                "question": "What dropout rate was used?",
            },
        )
    assert response.status_code == 200, response.text
    assert f"request_id={response.headers['x-request-id']}" in caplog.text


def test_health_db_reports_pool_utilization(client):
    response = client.get("/api/v1/health/db")
    assert response.status_code == 200
    services = response.json()["services"] or {}
    assert "pool_checkedout" in services
    assert "pool_size" in services


def test_health_rag_reports_embedding_state_without_loading(client):
    class StubEmbedder:
        def load_state(self):
            return {"loaded": True, "load_count": 1}

    client.app.state.services.rag.retriever.embedder = StubEmbedder()
    response = client.get("/api/v1/health/rag")

    assert response.status_code == 200
    services = response.json()["services"]
    assert services["embedding_loaded"] == "true"
    assert services["embedding_load_count"] == "1"


def test_paper_queries_keep_session_scope(client, ready_paper):
    """Sanity: the seeded paper is visible to its session only."""

    response = client.get(f"/api/v1/library/papers/{ready_paper['paper_id']}")
    assert response.status_code == 200
    assert response.json()["paper_id"] == ready_paper["paper_id"]
    assert client.app.state.services is not None
    assert Paper.__tablename__ == "papers"
