from __future__ import annotations

from dataclasses import fields

from rag.ingestion import contracts


def test_contract_types_come_from_the_backend() -> None:
    # There is no local mirror: the rag package must use the backend's types.
    assert contracts.CONTRACT_SOURCE == "backend"
    assert contracts.IngestionRequest.__module__ == "app.interfaces"
    assert contracts.ChunkDraft.__module__ == "app.interfaces"
    assert contracts.IngestionResult.__module__ == "app.interfaces"
    assert contracts.IngestionError.__module__ == "app.interfaces"


def test_ingestion_contract_fields() -> None:
    assert [field.name for field in fields(contracts.IngestionRequest)] == [
        "paper_id",
        "document_id",
        "external_id",
        "pdf_url",
        "title",
        "authors",
        "data_dir",
        "deadline_seconds",
        "cancel_event",
    ]
    assert [field.name for field in fields(contracts.ChunkDraft)] == [
        "chunk_index",
        "text",
        "embedding",
        "section_path",
        "section_level",
        "page_start",
        "page_end",
        "char_start",
        "char_end",
        "token_count",
        "quality_flags",
        "metadata",
    ]
    assert [field.name for field in fields(contracts.IngestionResult)] == [
        "storage_path",
        "content_hash",
        "chunks",
        "embedding_model",
        "embedding_revision",
        "embedding_dim",
        "embedding_normalized",
        "index_version",
        "chunking_version",
        "page_count",
        "references",
        "warnings",
        "processing_time_ms",
        "parser_name",
        "parser_version",
    ]


def test_ingestion_error_carries_code_and_details() -> None:
    error = contracts.IngestionError(
        "boom", code="bad_pdf", retryable=True, details={"page": 2}
    )
    assert error.message == "boom"
    assert error.code == "bad_pdf"
    assert error.retryable is True
    assert error.details == {"page": 2}
