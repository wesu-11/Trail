from __future__ import annotations

from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from app.models import Answer


def test_answer_retrieved_chunk_ids_is_uuid_array_on_postgres():
    ddl = str(
        CreateTable(Answer.__table__).compile(dialect=postgresql.dialect())
    )
    assert "retrieved_chunk_ids UUID[] NOT NULL" in ddl
