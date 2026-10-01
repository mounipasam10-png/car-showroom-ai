"""Pydantic schemas for structured AI outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class UserIntent(BaseModel):
    """Structured interpretation of a showroom request."""

    intent: Literal[
        "recommend",
        "compare",
        "details",
        "knowledge",
        "test_drive",
        "other",
    ] = "other"

    car_type: str | None = None

    budget: int | None = Field(
        default=None,
        ge=0,
    )

    fuel: str | None = None

    seats: int | None = Field(
        default=None,
        ge=1,
    )

    usage: list[str] = Field(
        default_factory=list,
    )

    sort_by: str | None = None

    needs_clarification: bool = False

    clarification_question: str | None = None


class RankedDocument(BaseModel):
    """One document selected by the reranker."""

    position: int = Field(
        ge=0,
    )

    relevance_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    reason: str


class RerankResult(BaseModel):
    """Validated output from the retrieval reranker."""

    rankings: list[RankedDocument]