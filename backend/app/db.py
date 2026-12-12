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


def create_engine_and_session_factory(database_url: str):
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
            kwargs["poolclass"] = StaticPool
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
