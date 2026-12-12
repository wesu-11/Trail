from __future__ import annotations


def test_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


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
