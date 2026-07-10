"""
Tool: get_upcoming_tests

Returns all future tests for a student, sorted by date (soonest first),
enriched with additional computed fields that the LLM uses for reasoning:

  - days_until      : calendar days remaining (0 = today, negative = past)
  - is_urgent       : True if the test is within 7 days
  - overlap_with_weak : topics covered by the test that are ALSO weak areas
                        (this tells the LLM which tests need the most urgent prep)

Called by the agent whenever the student asks:
  - "I have a test coming up. Help me prepare."
  - "What should I study this week?"
  - "Are there any urgent exams?"
"""
from __future__ import annotations

from assistant.data.loader import DataStore, StudentNotFoundError
from assistant.logging_config import get_logger

# Module-level structured logger
log = get_logger(__name__)


def get_upcoming_tests(student_id: str, data_store: DataStore) -> dict:
    """
    Retrieve upcoming tests for a student, sorted by date (soonest first).

    Enriches each test entry with:
      - days_until         : integer days from today until the test
      - is_urgent          : True when days_until <= 7 (defined in the model)
      - overlap_with_weak  : list of topics that appear in BOTH the test's
                             topic list AND the student's weak_topics list.
                             An empty list means this test covers only strong
                             areas — lower urgency for the student.

    Args:
        student_id:  The student's unique identifier (e.g. 'S123').
        data_store:  The application DataStore loaded at startup.

    Returns:
        A dict containing:
          - status          : "success" or "error"
          - student_id      : echoed back for the LLM
          - name            : student's full name
          - tests           : list of enriched test dicts (sorted soonest-first)
          - total_count     : number of upcoming tests found
          - has_urgent_tests: True if ANY test is within 7 days
    """
    log.info("tool.get_upcoming_tests.called", student_id=student_id)

    # ── Fetch student data ────────────────────────────────────────────────────
    # We need:
    #   profile    → weak_topics list (to compute overlap_with_weak)
    #   tests_data → the list of upcoming test objects
    try:
        profile = data_store.get_profile(student_id)
        tests_data = data_store.get_tests(student_id)
    except StudentNotFoundError as exc:
        # Structured error dict — the LLM can read this and respond gracefully
        log.warning("tool.get_upcoming_tests.student_not_found", student_id=student_id)
        return {"status": "error", "message": str(exc), "student_id": student_id}

    # Convert the student's weak topics to a set for O(1) membership checks
    # when computing overlap_with_weak for each test below.
    weak_set = set(profile.weak_topics)

    # get_sorted() returns tests in ascending date order (soonest first).
    # Past tests (days_until < 0) are excluded by the model's validator.
    sorted_tests = tests_data.get_sorted()

    # ── Enrich each test with computed fields ────────────────────────────────
    enriched = []
    for test in sorted_tests:
        # Find which test topics are also weak areas — this is the key signal
        # the LLM uses to prioritise test preparation. E.g. if a Maths test
        # covers Algebra and Algebra is a weak topic, the LLM should emphasise
        # Algebra revision before the test.
        overlap = [t for t in test.topics if t in weak_set]

        enriched.append(
            {
                "test_id": test.test_id,
                "test_name": test.test_name,
                "subject": test.subject,
                "date": test.date.isoformat(),        # ISO-8601 string for readability
                "days_until": test.days_until,        # computed property on the model
                "is_urgent": test.is_urgent,          # True when days_until <= 7
                "topics": test.topics,                # full list of topics the test covers
                "overlap_with_weak": overlap,         # subset of topics that are weak
                "duration_minutes": test.duration_minutes,
                "max_marks": test.max_marks,
            }
        )

    # ── Build the final result dict ──────────────────────────────────────────
    result = {
        "status": "success",
        "student_id": student_id,
        "name": profile.name,
        "tests": enriched,
        "total_count": len(enriched),
        # Convenience flag so the LLM can quickly branch its reasoning:
        # "has_urgent_tests=True → student needs immediate prep guidance"
        "has_urgent_tests": any(t["is_urgent"] for t in enriched),
    }

    log.info(
        "tool.get_upcoming_tests.done",
        student_id=student_id,
        count=len(enriched),
        has_urgent=result["has_urgent_tests"],
    )
    return result
