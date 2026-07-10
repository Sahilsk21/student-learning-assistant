"""
Unit tests for tools.

All tests run without a Gemini API key — the retriever is mocked where needed.
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from assistant.data.loader import DataStore
from assistant.models.materials import MaterialRecommendation
from assistant.tools.weak_topics import get_weak_topics
from assistant.tools.upcoming_tests import get_upcoming_tests
from assistant.tools.study_material import recommend_study_material
from assistant.tools.study_plan import get_study_plan
from assistant.tools.registry import ToolRegistry, TOOL_DECLARATIONS


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def store() -> DataStore:
    s = DataStore()
    s.load(data_dir=Path("data"))
    return s


@pytest.fixture
def mock_retriever(store):
    """A retriever that returns a fixed list of recommendations."""
    ret = MagicMock()
    mats = store.get_materials().materials
    ret.retrieve.return_value = [
        MaterialRecommendation(
            material_id=m.material_id,
            topic=m.topic,
            subject=m.subject,
            title=m.title,
            type=m.type,
            difficulty=m.difficulty,
            estimated_duration_minutes=m.estimated_duration_minutes,
            description=m.description,
            relevance_score=0.9,
            retrieval_method="mock",
            reason="mock recommendation",
        )
        for m in mats[:3]
    ]
    return ret


# ── get_weak_topics ───────────────────────────────────────────────────────────

class TestGetWeakTopics:
    def test_returns_success_for_valid_student(self, store):
        result = get_weak_topics("S123", store)
        assert result["status"] == "success"

    def test_weak_topics_list_non_empty(self, store):
        result = get_weak_topics("S123", store)
        assert len(result["weak_topics"]) > 0

    def test_expected_weak_topics_present(self, store):
        result = get_weak_topics("S123", store)
        assert "Algebra" in result["weak_topics"]
        assert "Quadratic Equations" in result["weak_topics"]

    def test_priority_order_is_set(self, store):
        result = get_weak_topics("S123", store)
        assert "priority_order" in result
        assert len(result["priority_order"]) == len(result["weak_topics"])

    def test_subject_scores_present(self, store):
        result = get_weak_topics("S123", store)
        subjects = [s["subject"] for s in result["subject_scores"]]
        assert "Mathematics" in subjects

    def test_daily_study_time_is_positive(self, store):
        result = get_weak_topics("S123", store)
        assert result["daily_study_time_minutes"] > 0

    def test_student_name_returned(self, store):
        result = get_weak_topics("S123", store)
        assert result["name"] == "Arjun"

    def test_unknown_student_returns_error(self, store):
        result = get_weak_topics("S999", store)
        assert result["status"] == "error"
        assert "S999" in result["message"]


# ── get_upcoming_tests ────────────────────────────────────────────────────────

class TestGetUpcomingTests:
    def test_returns_success(self, store):
        result = get_upcoming_tests("S123", store)
        assert result["status"] == "success"

    def test_has_tests_key(self, store):
        result = get_upcoming_tests("S123", store)
        assert "tests" in result
        assert isinstance(result["tests"], list)

    def test_total_count_matches(self, store):
        result = get_upcoming_tests("S123", store)
        assert result["total_count"] == len(result["tests"])

    def test_each_test_has_required_fields(self, store):
        result = get_upcoming_tests("S123", store)
        for test in result["tests"]:
            assert "test_name" in test
            assert "subject" in test
            assert "date" in test
            assert "days_until" in test
            assert "is_urgent" in test
            assert "overlap_with_weak" in test

    def test_overlap_with_weak_is_subset_of_topics(self, store):
        result = get_upcoming_tests("S123", store)
        for test in result["tests"]:
            for topic in test["overlap_with_weak"]:
                assert topic in test["topics"]

    def test_unknown_student_returns_error(self, store):
        result = get_upcoming_tests("S999", store)
        assert result["status"] == "error"


# ── recommend_study_material ──────────────────────────────────────────────────

class TestRecommendStudyMaterial:
    def test_returns_success(self, store, mock_retriever):
        result = recommend_study_material("S123", store, mock_retriever)
        assert result["status"] == "success"

    def test_recommendations_list_present(self, store, mock_retriever):
        result = recommend_study_material("S123", store, mock_retriever)
        assert "recommendations" in result
        assert isinstance(result["recommendations"], list)

    def test_with_explicit_topic(self, store, mock_retriever):
        result = recommend_study_material("S123", store, mock_retriever, topic="Algebra")
        assert result["status"] == "success"
        assert result["topic_filter"] == "Algebra"
        mock_retriever.retrieve.assert_called()

    def test_with_query_only(self, store, mock_retriever):
        result = recommend_study_material(
            "S123", store, mock_retriever, query="quadratic equations practice"
        )
        assert result["status"] == "success"

    def test_recommendation_has_required_fields(self, store, mock_retriever):
        result = recommend_study_material("S123", store, mock_retriever, topic="Algebra")
        for rec in result["recommendations"]:
            assert "material_id" in rec
            assert "title" in rec
            assert "topic" in rec
            assert "relevance_score" in rec
            assert "reason" in rec

    def test_limit_respected(self, store, mock_retriever):
        result = recommend_study_material("S123", store, mock_retriever, limit=2)
        assert len(result["recommendations"]) <= 2

    def test_unknown_student_returns_error(self, store, mock_retriever):
        result = recommend_study_material("S999", store, mock_retriever)
        assert result["status"] == "error"


# ── get_study_plan ────────────────────────────────────────────────────────────

class TestGetStudyPlan:
    def test_returns_success(self, store, mock_retriever):
        result = get_study_plan("S123", store, mock_retriever, days=7)
        assert result["status"] == "success"

    def test_plan_has_correct_day_count(self, store, mock_retriever):
        result = get_study_plan("S123", store, mock_retriever, days=5)
        assert len(result["daily_plan"]) == 5

    def test_each_day_has_required_fields(self, store, mock_retriever):
        result = get_study_plan("S123", store, mock_retriever, days=3)
        for day in result["daily_plan"]:
            assert "day" in day
            assert "date" in day
            assert "focus_topic" in day
            assert "study_minutes" in day
            assert "material" in day
            assert "reason" in day

    def test_study_minutes_matches_profile(self, store, mock_retriever):
        result = get_study_plan("S123", store, mock_retriever, days=3)
        profile = store.get_profile("S123")
        for day in result["daily_plan"]:
            assert day["study_minutes"] == profile.daily_study_time_minutes

    def test_topics_covered_is_populated(self, store, mock_retriever):
        result = get_study_plan("S123", store, mock_retriever, days=7)
        assert len(result["topics_covered"]) >= 1

    def test_unknown_student_returns_error(self, store, mock_retriever):
        result = get_study_plan("S999", store, mock_retriever)
        assert result["status"] == "error"


# ── ToolRegistry ──────────────────────────────────────────────────────────────

class TestToolRegistry:
    def test_declarations_count(self, store, mock_retriever):
        reg = ToolRegistry(store, mock_retriever)
        decls = reg.get_tool_declarations()
        assert len(decls) == 4

    def test_all_tool_names_present(self, store, mock_retriever):
        reg = ToolRegistry(store, mock_retriever)
        names = {d["name"] for d in reg.get_tool_declarations()}
        assert "get_weak_topics" in names
        assert "get_upcoming_tests" in names
        assert "recommend_study_material" in names
        assert "get_study_plan" in names

    def test_execute_get_weak_topics(self, store, mock_retriever):
        reg = ToolRegistry(store, mock_retriever)
        result_json = reg.execute("get_weak_topics", {"student_id": "S123"})
        import json
        result = json.loads(result_json)
        assert result["status"] == "success"

    def test_execute_unknown_tool_returns_error(self, store, mock_retriever):
        reg = ToolRegistry(store, mock_retriever)
        result_json = reg.execute("nonexistent_tool", {"student_id": "S123"})
        import json
        result = json.loads(result_json)
        assert result["status"] == "error"
        assert "Unknown tool" in result["message"]

    def test_each_declaration_has_required_schema_fields(self, store, mock_retriever):
        reg = ToolRegistry(store, mock_retriever)
        for decl in reg.get_tool_declarations():
            assert "name" in decl
            assert "description" in decl
            assert "parameters" in decl
            assert decl["parameters"]["type"] == "object"
