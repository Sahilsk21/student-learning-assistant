"""Models package — re-export all public models for convenience."""
from assistant.models.api import ChatRequest, ChatResponse, HealthResponse
from assistant.models.materials import (
    MaterialRecommendation,
    StudyMaterial,
    StudyMaterialCatalog,
)
from assistant.models.student import PerformanceHistory, StudentProfile, SubjectPerformance
from assistant.models.tests import UpcomingTest, UpcomingTestsData

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "HealthResponse",
    "MaterialRecommendation",
    "StudyMaterial",
    "StudyMaterialCatalog",
    "StudentProfile",
    "SubjectPerformance",
    "PerformanceHistory",
    "UpcomingTest",
    "UpcomingTestsData",
]
