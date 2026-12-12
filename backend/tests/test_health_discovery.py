from __future__ import annotations


def test_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["services"] == {
        "discovery": "ok",
        "ingestion": "ok",
        "retriever": "ok",
        "context_builder": "ok",
        "generator": "ok",
        "validator": "ok",
    }


def test_discovery_returns_items(client, bundle):
    response = client.get(
        "/api/v1/discovery/papers", params={"q": "transformer", "limit": 5}
    )
    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 1
    assert items[0]["external_id"] == "2401.00001"
    assert items[0]["source"] == "arxiv"
    assert bundle.discovery.search_calls == [("transformer", 5, 0)]


def test_discovery_rejects_blank_query(client):
    response = client.get("/api/v1/discovery/papers", params={"q": "   "})
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "invalid_query"


def test_discovery_rejects_bad_limit(client):
    response = client.get(
        "/api/v1/discovery/papers", params={"q": "test", "limit": 100}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_health_reports_degraded_when_rag_services_are_missing(settings, bundle):
    from fastapi.testclient import TestClient

    from app.interfaces import AppServices
    from app.main import create_app
    from app.providers import unavailable_rag_services

    application = create_app(
        settings=settings,
        services=AppServices(
            discovery=bundle.discovery,
            rag=unavailable_rag_services(),
        ),
        session_factory=lambda: None,
    )
    with TestClient(application) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["services"]["discovery"] == "ok"
    assert body["services"]["ingestion"] == "unavailable"
    assert body["services"]["retriever"] == "unavailable"
    assert body["services"]["context_builder"] == "unavailable"
    assert body["services"]["generator"] == "unavailable"
    assert body["services"]["validator"] == "unavailable"
