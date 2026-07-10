"""Tools package."""
from assistant.tools.registry import ToolRegistry
from assistant.tools.study_material import recommend_study_material
from assistant.tools.study_plan import get_study_plan
from assistant.tools.upcoming_tests import get_upcoming_tests
from assistant.tools.weak_topics import get_weak_topics

__all__ = [
    "ToolRegistry",
    "get_weak_topics",
    "get_upcoming_tests",
    "recommend_study_material",
    "get_study_plan",
]
