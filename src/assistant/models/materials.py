"""Pydantic models for study materials."""
from __future__ import annotations

from pydantic import BaseModel, Field


class StudyMaterial(BaseModel):
    """A single study resource (notes, video, practice set, etc.)."""
    material_id: str
    topic: str
    subject: str
    title: str
    type: str = Field(default="notes", description="notes | video | practice | quiz")
    difficulty: str = Field(default="intermediate", description="beginner | intermediate | advanced")
    estimated_duration_minutes: int = Field(default=30, ge=1)
    description: str = Field(default="")


class StudyMaterialCatalog(BaseModel):
    """Full catalog of study materials."""
    materials: list[StudyMaterial] = Field(default_factory=list)

    def get_by_topic(self, topic: str) -> list[StudyMaterial]:
        """Return all materials matching the topic (case-insensitive)."""
        return [m for m in self.materials if m.topic.lower() == topic.lower()]

    def get_by_id(self, material_id: str) -> StudyMaterial | None:
        """Return a material by its ID."""
        return next((m for m in self.materials if m.material_id == material_id), None)


class MaterialRecommendation(BaseModel):
    """A study material with retrieval metadata."""
    material_id: str
    topic: str
    subject: str
    title: str
    type: str
    difficulty: str
    estimated_duration_minutes: int
    description: str
    relevance_score: float = Field(ge=0.0, le=1.0, description="Cosine similarity score")
    retrieval_method: str = Field(description="semantic | structured | hybrid")
    reason: str = Field(description="Human-readable explanation of why this was recommended")
