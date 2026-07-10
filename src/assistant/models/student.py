"""Pydantic models for student data."""
from __future__ import annotations

from pydantic import BaseModel, Field


class SubjectPerformance(BaseModel):
    """Performance record for a single subject."""
    subject: str
    overall_score_percentage: float = Field(ge=0.0, le=100.0)


class StudentProfile(BaseModel):
    """Complete student profile with academic context."""
    student_id: str
    name: str
    grade: int = Field(ge=1, le=12)
    board: str
    target_exam: str
    daily_study_time_minutes: int = Field(ge=0)
    strong_topics: list[str] = Field(default_factory=list)
    weak_topics: list[str] = Field(default_factory=list)


class PerformanceHistory(BaseModel):
    """Subject-level performance history for a student."""
    student_id: str
    subject_performance: list[SubjectPerformance] = Field(default_factory=list)

    def get_score(self, subject: str) -> float | None:
        """Return the score for the given subject, case-insensitive."""
        for sp in self.subject_performance:
            if sp.subject.lower() == subject.lower():
                return sp.overall_score_percentage
        return None
