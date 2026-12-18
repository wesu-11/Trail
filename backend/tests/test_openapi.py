from __future__ import annotations


def test_openapi_lists_contract_endpoints(app):
    schema = app.openapi()
    paths = schema["paths"]
    assert set(paths) == {
        "/api/v1/health",
        "/api/v1/health/rag",
        "/api/v1/health/db",
        "/api/v1/discovery/papers",
        "/api/v1/library/papers",
        "/api/v1/library/papers/{paper_id}",
        "/api/v1/library/papers/{paper_id}/job",
        "/api/v1/library/papers/{paper_id}/retry",
        "/api/v1/library/jobs/{job_id}",
        "/api/v1/search",
        "/api/v1/ask",
        "/api/v1/answers/{answer_id}",
    }
    assert set(paths["/api/v1/library/papers"]) == {"get", "post"}
    assert {"200", "202"} <= set(paths["/api/v1/library/papers"]["post"]["responses"])
    assert set(paths["/api/v1/library/papers/{paper_id}"]) == {"get", "delete"}
    assert set(paths["/api/v1/library/papers/{paper_id}/job"]) == {"get"}
    assert set(paths["/api/v1/library/papers/{paper_id}/retry"]) == {"post"}
    assert set(paths["/api/v1/library/jobs/{job_id}"]) == {"get"}
    job_schema = schema["components"]["schemas"]["IngestionJobInfo"]
    assert {"job_id", "paper_id", "status", "attempts"} <= set(job_schema["properties"])
    assert set(paths["/api/v1/search"]) == {"post"}
    assert set(paths["/api/v1/ask"]) == {"post"}


def test_openapi_add_response_fields(app):
    schema = app.openapi()
    add_schema = schema["components"]["schemas"]["AddPaperResponse"]
    assert {"paper_id", "status", "chunk_count", "references_count"} <= set(
        add_schema["properties"]
    )
    assert set(add_schema["required"]) == {"paper_id", "status"}


def test_error_envelope_shape(client):
    response = client.get("/api/v1/library/papers/not-a-uuid")
    assert response.status_code == 400
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "details"}


def test_document_schema_does_not_expose_storage_path(app):
    schema = app.openapi()
    document_schema = schema["components"]["schemas"]["DocumentInfo"]
    assert "storage_path" not in document_schema["properties"]
