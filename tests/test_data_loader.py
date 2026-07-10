
from __future__ import annotations

from pathlib import Path

import pytest

from assistant.data.loader import DataStore, StudentNotFoundError
from assistant.models.student import PerformanceHistory, StudentProfile


class TestDataStoreLoading:
    def test_load_student_profile(self, data_store: DataStore) -> None:
        profile = data_store.get_profile("S123")
        assert isinstance(profile, StudentProfile)
        assert profile.name == "Arjun"
        assert profile.grade == 10
        assert profile.board == "CBSE"

    def test_weak_topics_present(self, data_store: DataStore) -> None:
        profile = data_store.get_profile("S123")
        assert "Algebra" in profile.weak_topics
        assert "Quadratic Equations" in profile.weak_topics
        assert "Light - Reflection and Refraction" in profile.weak_topics

    def test_strong_topics_present(self, data_store: DataStore) -> None:
        profile = data_store.get_profile("S123")
        assert "Linear Equations" in profile.strong_topics
        assert "Chemical Reactions" in profile.strong_topics

    def test_load_performance_history(self, data_store: DataStore) -> None:
        perf = data_store.get_performance("S123")
        assert isinstance(perf, PerformanceHistory)
        assert len(perf.subject_performance) == 2

    def test_get_score_mathematics(self, data_store: DataStore) -> None:
        perf = data_store.get_performance("S123")
        score = perf.get_score("Mathematics")
        assert score == 52.0

    def test_get_score_science(self, data_store: DataStore) -> None:
        perf = data_store.get_performance("S123")
        score = perf.get_score("Science")
        assert score == 63.0

    def test_get_score_unknown_subject(self, data_store: DataStore) -> None:
        perf = data_store.get_performance("S123")
        assert perf.get_score("History") is None

    def test_load_upcoming_tests(self, data_store: DataStore) -> None:
        tests = data_store.get_tests("S123")
        assert len(tests.upcoming_tests) >= 1
        math_test = next(t for t in tests.upcoming_tests if t.subject == "Mathematics")
        assert "Algebra" in math_test.topics
        assert "Quadratic Equations" in math_test.topics

    def test_load_study_materials(self, data_store: DataStore) -> None:
        catalog = data_store.get_materials()
        assert len(catalog.materials) >= 3
        ids = [m.material_id for m in catalog.materials]
        assert "M101" in ids
        assert "M103" in ids
        assert "M105" in ids

    def test_catalog_get_by_topic(self, data_store: DataStore) -> None:
        catalog = data_store.get_materials()
        algebra_mats = catalog.get_by_topic("Algebra")
        assert len(algebra_mats) >= 1
        assert all(m.topic == "Algebra" for m in algebra_mats)

    def test_unknown_student_raises(self, data_store: DataStore) -> None:
        with pytest.raises(StudentNotFoundError):
            data_store.get_profile("S999")

    def test_known_student_ids(self, data_store: DataStore) -> None:
        assert "S123" in data_store.known_student_ids

    def test_data_store_not_loaded_raises(self) -> None:
        """A fresh DataStore should raise RuntimeError before load() is called."""
        fresh = DataStore()
        with pytest.raises(RuntimeError, match="load\\(\\)"):
            fresh.get_profile("S123")

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        """Missing data file should raise FileNotFoundError with clear message."""
        fresh = DataStore()
        with pytest.raises(FileNotFoundError):
            fresh.load(data_dir=tmp_path)  # empty directory


class TestUpcomingTestModel:
    def test_days_until_property(self, data_store: DataStore) -> None:
        tests = data_store.get_tests("S123")
        for test in tests.upcoming_tests:
            # days_until should be an integer (could be negative if test is past)
            assert isinstance(test.days_until, int)

    def test_get_sorted_excludes_overdue(self, data_store: DataStore) -> None:
        tests = data_store.get_tests("S123")
        sorted_tests = tests.get_sorted()
        assert all(not t.is_overdue for t in sorted_tests)

    def test_get_topics_under_test(self, data_store: DataStore) -> None:
        tests = data_store.get_tests("S123")
        topics = tests.get_topics_under_test()
        # All upcoming test topics should be returned as a flat list
        assert isinstance(topics, list)
