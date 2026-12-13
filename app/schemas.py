"""Pydantic request and response models for the FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Incoming customer question payload."""

    question: str = Field(..., min_length=1, description="Customer question in English or Hebrew.")


class Source(BaseModel):
    """A single document passage used to ground the answer."""

    document: str = Field(..., description="File name of the source document.")
    passage: str = Field(..., description="Text of the retrieved chunk.")


class AskResponse(BaseModel):
    """Structured RAG response matching the task contract."""

    answer: str = Field(..., description="Short answer in the same language as the question.")
    answerable: bool = Field(
        ...,
        description="False when the documents do not contain enough information to answer.",
    )
    sources: list[Source] = Field(
        default_factory=list,
        max_length=5,
        description="Passages used to answer the question, ordered best first (up to 5).",
    )


class HealthResponse(BaseModel):
    """Service health and index readiness summary."""

    status: str
    indexed_chunks: int
    indexed_documents: int
