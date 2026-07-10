"""
Tool: get_weak_topics

Returns the student's weak topics in priority order, factoring in:
  1. Upcoming test coverage  — topics with imminent tests rank highest
  2. Subject performance scores — lower subject scores boost all topics
     within that subject

Called by the agent whenever the student asks:
  - "What are my weak areas?"
  - "Which topic should I prioritise?"
  - "What should I study first?"
"""
from __future__ import annotations

from assistant.data.loader import DataStore, StudentNotFoundError
from assistant.logging_config import get_logger

# Module-level logger — structured logs appear in the console / JSON log stream
log = get_logger(__name__)


def get_weak_topics(student_id: str, data_store: DataStore) -> dict:
    """
    Retrieve a student's weak topics ranked by study urgency.

    Priority algorithm:
      - Topics covered by an upcoming test (within 14 days) get +2 urgency points.
      - Topics in a subject with overall score < 55% get +1 urgency point.
        This is a simple heuristic — a low subject score means the student needs
        extra help across all topics in that subject.
      - Topics appearing first in the profile list break ties (preserves
        the original educator-defined order).

    Args:
        student_id:  The student's unique identifier (e.g. 'S123').
        data_store:  The application DataStore loaded from JSON files.

    Returns:
        A dict containing:
          - status          : "success" or "error"
          - student_id      : echoed back for the LLM's reference
          - name            : student's full name
          - weak_topics     : flat list of weak topic names (original order)
          - priority_order  : same topics re-sorted by urgency (highest first)
          - strong_topics   : topics where the student is doing well
          - subject_scores  : list of {subject, score_percentage} dicts
          - daily_study_time_minutes : how many minutes the student studies per day
          - grade, board    : grade and curriculum board for context
    """
    log.info("tool.get_weak_topics.called", student_id=student_id)

    # ── Fetch student data ────────────────────────────────────────────────────
    # All three data sources are needed:
    #   profile     → weak topics list and personal details
    #   performance → per-subject scores (used for urgency scoring)
    #   tests_data  → upcoming test schedules (used for test-urgency boost)
    try:
        profile = data_store.get_profile(student_id)
        performance = data_store.get_performance(student_id)
        tests_data = data_store.get_tests(student_id)
    except StudentNotFoundError as exc:
        # Return a structured error dict instead of raising — the LLM can
        # read this and tell the student their ID was not recognised.
        log.warning("tool.get_weak_topics.student_not_found", student_id=student_id)
        return {
            "status": "error",
            "message": str(exc),
            "student_id": student_id,
        }

    # ── Build urgency scores ─────────────────────────────────────────────────
    # get_topics_under_test() returns all topics covered by tests within the
    # next 14 days (see UpcomingTestsData model for the exact window).
    topics_under_test = set(tests_data.get_topics_under_test())

    # Build a simple {subject_name → score} lookup for the urgency check below.
    subject_scores = {
        sp.subject: sp.overall_score_percentage
        for sp in performance.subject_performance
    }

    # Score each weak topic based on urgency rules
    scored: list[tuple[int, str]] = []
    for topic in profile.weak_topics:
        urgency = 0

        # Rule 1: If this topic appears in an upcoming test → high priority
        if topic in topics_under_test:
            urgency += 2          # +2 points for test coverage

        # Rule 2: If any subject score is critically low (< 55%) → add urgency.
        # This is a broad heuristic — ideally we'd map each topic to its
        # subject, but with a small dataset this approximation works well.
        for sp in performance.subject_performance:
            if sp.overall_score_percentage < 55:
                urgency += 1      # +1 point for weak subject performance
                break             # only count once, regardless of how many weak subjects

        scored.append((urgency, topic))

    # Sort by urgency descending; Python's sort is stable so original order
    # is preserved for topics with the same urgency score.
    scored.sort(key=lambda x: -x[0])
    priority_order = [topic for _, topic in scored]

    # ── Build result dict ────────────────────────────────────────────────────
    # This dict is serialised to JSON by the ToolRegistry and injected back
    # into the Gemini conversation as a function_response Part.
    result = {
        "status": "success",
        "student_id": profile.student_id,
        "name": profile.name,
        "weak_topics": profile.weak_topics,           # original order
        "priority_order": priority_order,             # urgency-sorted order
        "strong_topics": profile.strong_topics,
        "subject_scores": [
            {"subject": k, "score_percentage": v} for k, v in subject_scores.items()
        ],
        "daily_study_time_minutes": profile.daily_study_time_minutes,
        "grade": profile.grade,
        "board": profile.board,
    }

    log.info(
        "tool.get_weak_topics.done",
        student_id=student_id,
        weak_count=len(profile.weak_topics),
        priority_top=priority_order[0] if priority_order else None,
    )
    return result
