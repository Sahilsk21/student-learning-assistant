"""
Data loader — reads and validates all JSON files into Pydantic models.

Design:
  - Loaded once at application startup and cached in a DataStore singleton.
  - All access is via the DataStore which raises clear errors if a student
    is not found, making multi-student extension trivial (just add more files
    or a real DB later).
"""
from __future__ import annotations

import json
from pathlib import Path

from assistant.config import settings
from assistant.logging_config import get_logger
from assistant.models.materials import StudyMaterialCatalog
from assistant.models.student import PerformanceHistory, StudentProfile
from assistant.models.tests import UpcomingTestsData

log = get_logger(__name__)


class StudentNotFoundError(KeyError):
    """Raised when a student_id is not present in the loaded data."""

    def __init__(self, student_id: str, available: list[str]) -> None:
        self.student_id = student_id
        self.available = available
        super().__init__(
            f"Student '{student_id}' not found. Available students: {available}"
        )


class DataStore:
    """
    In-memory data store loaded from JSON files.

    Supports multiple students (one profile file each).  Currently wired to a
    single student (S123) for Phase 1, but the dict-based lookup pattern makes
    it trivial to extend.
    """

    def __init__(self) -> None:
        self._profiles: dict[str, StudentProfile] = {}
        self._performance: dict[str, PerformanceHistory] = {}
        self._tests: dict[str, UpcomingTestsData] = {}
        self._materials: StudyMaterialCatalog | None = None
        self._loaded: bool = False

    # ── Loading ───────────────────────────────────────────────────────────────

    def load(self, data_dir: Path | None = None) -> None:
        """Load all JSON files from data_dir and validate with Pydantic."""
        base = Path(data_dir) if data_dir else settings.data_dir

        log.info("loading_data", data_dir=str(base))

        profile = self._load_json(base / "student_profile.json")
        student = StudentProfile.model_validate(profile)
        self._profiles[student.student_id] = student
        log.info("loaded_profile", student_id=student.student_id, name=student.name)

        perf_raw = self._load_json(base / "performance_history.json")
        perf = PerformanceHistory.model_validate(perf_raw)
        self._performance[perf.student_id] = perf
        log.info("loaded_performance", student_id=perf.student_id)

        tests_raw = self._load_json(base / "upcoming_tests.json")
        tests = UpcomingTestsData.model_validate(tests_raw)
        self._tests[tests.student_id] = tests
        log.info("loaded_tests", student_id=tests.student_id, count=len(tests.upcoming_tests))

        materials_raw = self._load_json(base / "study_materials.json")
        self._materials = StudyMaterialCatalog.model_validate(materials_raw)
        log.info("loaded_materials", count=len(self._materials.materials))

        self._loaded = True
        log.info("data_store_ready")

    @staticmethod
    def _load_json(path: Path) -> dict:
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    # ── Accessors ─────────────────────────────────────────────────────────────

    def _check_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError("DataStore.load() must be called before accessing data.")

    def get_profile(self, student_id: str) -> StudentProfile:
        self._check_loaded()
        if student_id not in self._profiles:
            raise StudentNotFoundError(student_id, list(self._profiles.keys()))
        return self._profiles[student_id]

    def get_performance(self, student_id: str) -> PerformanceHistory:
        self._check_loaded()
        if student_id not in self._performance:
            raise StudentNotFoundError(student_id, list(self._profiles.keys()))
        return self._performance[student_id]

    def get_tests(self, student_id: str) -> UpcomingTestsData:
        self._check_loaded()
        if student_id not in self._tests:
            raise StudentNotFoundError(student_id, list(self._profiles.keys()))
        return self._tests[student_id]

    def get_materials(self) -> StudyMaterialCatalog:
        self._check_loaded()
        assert self._materials is not None
        return self._materials

    @property
    def known_student_ids(self) -> list[str]:
        return list(self._profiles.keys())


# ── Application-level singleton ───────────────────────────────────────────────
data_store = DataStore()
