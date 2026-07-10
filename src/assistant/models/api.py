"""API request / response Pydantic schemas."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming query to the /chat endpoint."""
    student_id: str = Field(
        ...,
        pattern=r"^S\d+$",
        description="Student ID (e.g. S123)",
        examples=["S123"],
    )
    query: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Natural language question from the student",
        examples=["I am weak in Algebra. What should I do next?"],
    )


class ChatResponse(BaseModel):
    """Response from the /chat endpoint."""
    student_id: str
    query: str
    response: str
    tools_called: list[str] = Field(
        default_factory=list,
        description="Names of tools invoked during this request",
    )


class HealthResponse(BaseModel):
    """Liveness/readiness check."""
    status: str = "ok"
    version: str = "0.1.0"
    llm_provider: str
    embedding_model: str
