from __future__ import annotations

import hashlib
import logging
import secrets
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import IngestionJob, Paper, ResearchSession

logger = logging.getLogger("trail.sessions")

SessionFactory = Callable[[], Session]

# Touch last_seen_at at most this often per session (sliding inactivity
# expiry without a write on every request).
TOUCH_INTERVAL = timedelta(seconds=60)


@dataclass(frozen=True)
class ResolvedSession:
    session_id: uuid.UUID
    # Raw cookie token to set on the response, present only when a new
    # session was created (or an expired/invalid one rotated). Never log it.
    new_token: str | None = None


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _as_aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _is_expired(session: ResearchSession, now: datetime, ttl_hours: float) -> bool:
    last_seen = _as_aware(session.last_seen_at)
    if last_seen is None:
        return True
    return last_seen <= now - timedelta(hours=ttl_hours)


def _sql_cutoff(db: Session, cutoff: datetime) -> datetime:
    """Adapt the cutoff bind value to how the dialect stores timestamps."""

    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        return cutoff
    return cutoff.replace(tzinfo=None)


def has_active_ingestion(
    db: Session,
    research_session_id: uuid.UUID,
    *,
    now: datetime,
    processing_stale_seconds: float,
    active_paper_ids: Iterable[uuid.UUID] = (),
) -> bool:
    """True when the session has a paper whose ingestion may still run.

    Checks both the in-process ingestion registry (a worker may be running
    right now) and the database processing state (a recently started
    ``processing`` row). Stale processing rows (interrupted workers) do not
    block cleanup or deletion.
    """

    active = set(active_paper_ids)
    # The durable job queue is authoritative: a queued or running job for
    # this session blocks cleanup regardless of in-process registries
    # (which are empty after a restart).
    active_job = db.scalars(
        select(IngestionJob)
        .join(Paper, IngestionJob.paper_id == Paper.id)
        .where(
            Paper.session_id == research_session_id,
            IngestionJob.status.in_(("queued", "running")),
        )
        .limit(1)
    ).first()
    if active_job is not None:
        return True
    papers = db.scalars(
        select(Paper).where(
            Paper.session_id == research_session_id,
            Paper.status.in_(("queued", "processing")),
        )
    ).all()
    for paper in papers:
        if paper.id in active:
            return True
        if paper.status == "queued":
            # Orphan queued rows (no job) only block cleanup while fresh;
            # the startup reconciliation fails stale ones explicitly.
            touched = _as_aware(paper.updated_at) or _as_aware(paper.added_at)
            if touched is None:
                return True
            if (now - touched).total_seconds() <= processing_stale_seconds:
                return True
            continue
        started = _as_aware(paper.processing_started_at)
        if started is None:
            return True
        if (now - started).total_seconds() <= processing_stale_seconds:
            return True
    return False


def cleanup_expired_sessions(
    session_factory: SessionFactory,
    *,
    now: datetime | None = None,
    ttl_hours: float = 24.0,
    processing_stale_seconds: float = 600.0,
    active_paper_ids: Iterable[uuid.UUID] = (),
    limit: int = 100,
) -> int:
    """Delete sessions inactive for at least ``ttl_hours``; return the count.

    Deletion cascades (ORM + ``ON DELETE CASCADE``) to the session's papers,
    documents, chunks, queries, answers and citations. Sessions with an
    active or recently started ingestion are skipped so cleanup never
    interferes with in-flight work. Each candidate is re-checked inside its
    own transaction right before deletion.
    """

    now = _as_aware(now) or datetime.now(UTC)
    active = tuple(active_paper_ids)
    cutoff = now - timedelta(hours=ttl_hours)
    deleted = 0
    db = session_factory()
    try:
        candidate_ids = db.scalars(
            select(ResearchSession.id)
            .where(ResearchSession.last_seen_at <= _sql_cutoff(db, cutoff))
            .order_by(ResearchSession.last_seen_at)
            .limit(limit)
        ).all()
    except Exception:  # noqa: BLE001 - cleanup must never break a request
        logger.exception("Expired-session sweep failed to list candidates")
        db.rollback()
        return 0
    finally:
        db.close()

    for session_id in candidate_ids:
        db = session_factory()
        try:
            research_session = db.get(ResearchSession, session_id)
            if research_session is None or not _is_expired(
                research_session, now, ttl_hours
            ):
                continue
            if has_active_ingestion(
                db,
                session_id,
                now=now,
                processing_stale_seconds=processing_stale_seconds,
                active_paper_ids=active,
            ):
                continue
            db.delete(research_session)
            db.commit()
            deleted += 1
        except Exception:  # noqa: BLE001
            logger.exception("Failed to clean up expired session %s", session_id)
            db.rollback()
        finally:
            db.close()
    if deleted:
        logger.info("Cleaned up %d expired research session(s)", deleted)
    return deleted


def resolve_or_create_session(
    session_factory: SessionFactory,
    token: str | None,
    *,
    now: datetime | None = None,
    ttl_hours: float = 24.0,
    processing_stale_seconds: float = 600.0,
    active_paper_ids: Iterable[uuid.UUID] = (),
) -> ResolvedSession:
    """Return the session for ``token``, creating a fresh one when needed.

    A missing, unknown, or expired (inactive >= ``ttl_hours``) token rotates
    to a brand-new empty session; the caller sets the returned token as the
    browser-session cookie. An expired session is deleted immediately unless
    it has an active ingestion, in which case deferred cleanup removes it
    once that ingestion settles.
    """

    now = _as_aware(now) or datetime.now(UTC)
    db = session_factory()
    try:
        existing: ResearchSession | None = None
        if token:
            existing = db.scalar(
                select(ResearchSession).where(
                    ResearchSession.token_hash == hash_session_token(token)
                )
            )
        if existing is not None and not _is_expired(existing, now, ttl_hours):
            last_seen = _as_aware(existing.last_seen_at)
            if last_seen is None or now - last_seen > TOUCH_INTERVAL:
                existing.last_seen_at = now
                db.commit()
            return ResolvedSession(session_id=existing.id)

        if existing is not None and not has_active_ingestion(
            db,
            existing.id,
            now=now,
            processing_stale_seconds=processing_stale_seconds,
            active_paper_ids=active_paper_ids,
        ):
            db.delete(existing)
            db.commit()

        new_token = secrets.token_urlsafe(32)
        created = ResearchSession(
            token_hash=hash_session_token(new_token),
            created_at=now,
            last_seen_at=now,
        )
        db.add(created)
        db.commit()
        return ResolvedSession(session_id=created.id, new_token=new_token)
    finally:
        db.close()
