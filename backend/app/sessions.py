"""Persistent per-visitor session store backed by PostgreSQL."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select

from .database import SessionLocal
from .models import ChatSession


@dataclass
class Session:
    id: str
    filters: dict = field(default_factory=dict)
    shown: list[str] = field(default_factory=list)
    last_cars: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    touched: float = field(default_factory=time.time)

    def reset(self) -> None:
        self.filters.clear()
        self.shown.clear()
        self.last_cars.clear()
        self.history.clear()
        self.touched = time.time()


class SessionStore:
    def __init__(
        self,
        ttl_seconds: int = 3600,
        max_sessions: int = 5000,
    ):
        self.ttl = ttl_seconds
        self.max = max_sessions

    def get(self, session_id: str | None) -> Session:
        """
        Load an existing session from PostgreSQL.

        If the session does not exist, create a new one.
        """

        self._evict()

        if not session_id or len(session_id) > 64:
            session_id = uuid.uuid4().hex

        with SessionLocal() as db:
            row = db.get(ChatSession, session_id)

            if row is None:
                session = Session(id=session_id)
                self.save(session)
                return session

            session = Session(
                id=row.id,
                filters=dict(row.filters or {}),
                shown=list(row.shown or []),
                last_cars=list(row.last_cars or []),
                history=list(row.history or []),
                touched=row.touched.timestamp(),
            )

        return session

    def save(self, session: Session) -> None:
        """
        Insert or update a session in PostgreSQL.
        """

        session.touched = time.time()

        touched_datetime = datetime.fromtimestamp(
            session.touched,
            tz=timezone.utc,
        )

        with SessionLocal() as db:
            row = db.get(ChatSession, session.id)

            if row is None:
                row = ChatSession(
                    id=session.id,
                    filters=dict(session.filters),
                    shown=list(session.shown),
                    last_cars=list(session.last_cars),
                    history=list(session.history),
                    touched=touched_datetime,
                )

                db.add(row)

            else:
                row.filters = dict(session.filters)
                row.shown = list(session.shown)
                row.last_cars = list(session.last_cars)
                row.history = list(session.history)
                row.touched = touched_datetime

            db.commit()

    def _evict(self) -> None:
        """
        Remove expired sessions and enforce the maximum session count.
        """

        cutoff = datetime.now(timezone.utc) - timedelta(
            seconds=self.ttl
        )

        with SessionLocal() as db:
            # Remove expired sessions.
            db.execute(
                delete(ChatSession).where(
                    ChatSession.touched < cutoff
                )
            )

            db.commit()

            # Check how many sessions remain.
            count = db.scalar(
                select(func.count()).select_from(ChatSession)
            ) or 0

            overflow = count - self.max

            if overflow > 0:
                oldest_ids = list(
                    db.scalars(
                        select(ChatSession.id)
                        .order_by(ChatSession.touched.asc())
                        .limit(overflow)
                    )
                )

                if oldest_ids:
                    db.execute(
                        delete(ChatSession).where(
                            ChatSession.id.in_(oldest_ids)
                        )
                    )

                    db.commit()

    def __len__(self) -> int:
        """
        Return the number of persisted sessions.
        """

        with SessionLocal() as db:
            return (
                db.scalar(
                    select(func.count()).select_from(ChatSession)
                )
                or 0
            )