from __future__ import annotations

from dataclasses import fields

import pytest

from rag.ingestion import contracts


def test_contract_source_is_known() -> None:
    assert contracts.CONTRACT_SOURCE in {"backend", "mirror"}


def test_mirror_matches_backend_contract_when_available() -> None:
    try:
        from app.interfaces import (  # type: ignore[import-not-found]
            ChunkDraft,
            IngestionRequest,
            IngestionResult,
        )
    except ImportError:
        pytest.skip("backend package is not on the path in this checkout")

    pairs = [
        (contracts.IngestionRequest, IngestionRequest),
        (contracts.ChunkDraft, ChunkDraft),
        (contracts.IngestionResult, IngestionResult),
    ]
    for local, backend in pairs:
        local_fields = [field.name for field in fields(local)]
        backend_fields = [field.name for field in fields(backend)]
        assert local_fields == backend_fields


def test_ingestion_error_carries_code_and_details() -> None:
    error = contracts.IngestionError(
        "boom", code="bad_pdf", retryable=True, details={"page": 2}
    )
    assert error.message == "boom"
    assert error.code == "bad_pdf"
    assert error.retryable is True
    assert error.details == {"page": 2}
