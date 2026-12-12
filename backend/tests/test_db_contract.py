from __future__ import annotations

from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from app.models import Answer, Chunk, Document, Paper


def test_answer_retrieved_chunk_ids_is_uuid_array_on_postgres():
    ddl = str(CreateTable(Answer.__table__).compile(dialect=postgresql.dialect()))
    assert "retrieved_chunk_ids UUID[] NOT NULL" in ddl


def test_postgres_ddl_enforces_embedding_and_pdf_contracts():
    document_ddl = str(
        CreateTable(Document.__table__).compile(dialect=postgresql.dialect())
    )
    chunk_ddl = str(CreateTable(Chunk.__table__).compile(dialect=postgresql.dialect()))
    paper_ddl = str(CreateTable(Paper.__table__).compile(dialect=postgresql.dialect()))

    assert "CONSTRAINT ck_documents_embedding_dim CHECK (embedding_dim = 384)" in (
        document_ddl
    )
    assert (
        "CONSTRAINT ck_documents_embedding_model "
        "CHECK (embedding_model = 'all-MiniLM-L6-v2')"
    ) in document_ddl
    assert (
        "CONSTRAINT ck_chunks_embedding_model "
        "CHECK (embedding_model = 'all-MiniLM-L6-v2')"
    ) in chunk_ddl
    assert "CONSTRAINT ck_papers_ready_requires_pdf_url" in paper_ddl
