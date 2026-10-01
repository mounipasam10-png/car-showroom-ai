from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class Car(Base):
    __tablename__ = "cars"

    id: Mapped[str] = mapped_column(
        String(80),
        primary_key=True,
    )

    name: Mapped[str] = mapped_column(
        String(120),
        unique=True,
        nullable=False,
    )

    type: Mapped[str] = mapped_column(
        String(20),
        index=True,
        nullable=False,
    )

    price: Mapped[int] = mapped_column(
        Integer,
        index=True,
        nullable=False,
    )

    fuel: Mapped[str] = mapped_column(
        String(20),
        index=True,
        nullable=False,
    )

    mpg: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    seats: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    cargo_cu_ft: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    usage: Mapped[list[str]] = mapped_column(
        ARRAY(String),
        nullable=False,
    )

    description: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    def to_dict(self) -> dict:
        return {
            column.name: getattr(self, column.name)
            for column in self.__table__.columns
        }


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
    )

    filters: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
        default=dict,
        nullable=False,
    )

    shown: Mapped[list[str]] = mapped_column(
        ARRAY(String),
        default=list,
        nullable=False,
    )

    last_cars: Mapped[list[str]] = mapped_column(
        ARRAY(String),
        default=list,
        nullable=False,
    )

    history: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        default=list,
        nullable=False,
    )

    touched: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )