from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import JSON, MetaData, TypeDecorator, Uuid
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, sessionmaker

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {
        dict[str, Any]: JSON,
        list[Any]: JSON,
    }


class Vector384(TypeDecorator):
    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect):
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(384))
        return dialect.type_descriptor(JSON())


class JSONBType(TypeDecorator):
    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(JSONB())
        return dialect.type_descriptor(JSON())


class UUIDArray(TypeDecorator):
    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(ARRAY(Uuid()))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value, dialect: Dialect):
        if value is None:
            return None
        identifiers = [
            item if isinstance(item, uuid.UUID) else uuid.UUID(str(item))
            for item in value
        ]
        if dialect.name == "postgresql":
            return identifiers
        return [str(item) for item in identifiers]

    def process_result_value(self, value, dialect: Dialect):
        if value is None:
            return None
        return [
            item if isinstance(item, uuid.UUID) else uuid.UUID(str(item))
            for item in value
        ]


def create_engine_and_session_factory(
    database_url: str,
    *,
    pool_size: int | None = None,
    max_overflow: int | None = None,
) -> tuple[Any, Any]:
    """Create a SQLAlchemy engine and session factory.

    Pool sizes may be overridden via keyword arguments; if omitted, the
    values from ``app.config.Settings`` are used.

    For SQLite an in-process ``StaticPool`` is used; for PostgreSQL the
    default ``QueuePool`` is configured with the given size/overflow.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is required; refusing to use an empty database URL."
        )

    kwargs: dict[str, Any] = {"pool_pre_ping": True}

    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if database_url in {"sqlite://", "sqlite:///:memory:"}:
            # StaticPool accepts no pool_size/max_overflow.
            kwargs["poolclass"] = StaticPool
    else:
        # PostgreSQL (or other DBAPI): QueuePool with explicit settings.
        # Read Settings lazily: SQLite callers (unit tests) must not need a
        # configured DATABASE_URL just to build an in-memory engine.
        from app.config import get_settings  # late import to avoid circular deps

        settings = get_settings()
        kwargs["pool_size"] = (
            pool_size if pool_size is not None else settings.pg_pool_size
        )
        kwargs["max_overflow"] = (
            max_overflow if max_overflow is not None else settings.pg_max_overflow
        )

    engine = create_engine(database_url, **kwargs)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    return engine, factory


__all__ = [
    "Base",
    "JSONBType",
    "UUIDArray",
    "Vector384",
    "create_engine_and_session_factory",
]
