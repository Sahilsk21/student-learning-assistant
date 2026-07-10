"""
Tool: get_study_plan

Generates a personalised day-by-day study schedule for the next N days.

Allocation strategy (in priority order):
  1. Topics with upcoming tests are front-loaded — the earlier the test,
     the sooner the topic appears in the plan.
  2. Remaining weak topics (no upcoming test) fill the remaining days.
  3. Each day is assigned one focus topic using round-robin cycling so
     that all weak topics get coverage within the plan window.
  4. Each day entry includes the single best-matching study material
     for that day's topic (retrieved via HybridRetriever).

Called by the agent when the student asks:
  - "Give me a study plan for this week."
  - "What should I study over the next 7 days?"
  - "Create a revision schedule for me."
"""
from __future__ import annotations

from datetime import date, timedelta

from assistant.data.loader import DataStore, StudentNotFoundError
from assistant.logging_config import get_logger
from assistant.retrieval.hybrid import HybridRetriever

# Module-level structured logger
log = get_logger(__name__)


def get_study_plan(
    student_id: str,
    data_store: DataStore,
    retriever: HybridRetriever,
    days: int = 7,
) -> dict:
    """
    Generate a structured day-by-day study plan for the next `days` days.

    Each day in the plan contains:
      - date           : the calendar date for that study day (ISO-8601)
      - focus_topic    : the single topic to study that day
      - study_minutes  : how long the student has available (from profile)
      - material       : the best study material for that topic (id + title + type)
      - related_test   : name of any upcoming test that covers this topic
                         (helps the student see WHY this topic was chosen today)
      - reason         : human-readable explanation of today's selection

    Args:
        student_id:  The student's unique identifier (e.g. 'S123').
        data_store:  Application DataStore (loaded from JSON at startup).
        retriever:   Pre-built HybridRetriever to find study materials.
        days:        Number of days to plan (default 7, max recommended 14).

    Returns:
        A dict containing:
          - status              : "success" or "error"
          - student_id          : echoed back
          - name                : student's full name
          - plan_duration_days  : number of days planned
          - daily_study_minutes : minutes available per day (from profile)
          - daily_plan          : list of day-dicts (one per day)
          - topics_covered      : deduplicated list of topics in the plan
    """
    log.info("tool.get_study_plan.called", student_id=student_id, days=days)

    # ── Fetch student data ────────────────────────────────────────────────────
    # profile   → weak topics, grade/board, daily study time
    # tests_data → upcoming tests used to prioritise topics with imminent exams
    try:
        profile = data_store.get_profile(student_id)
        tests_data = data_store.get_tests(student_id)
    except StudentNotFoundError as exc:
        return {"status": "error", "message": str(exc), "student_id": student_id}

    daily_minutes = profile.daily_study_time_minutes  # from student profile JSON
    today = date.today()                              # plan starts from today
    sorted_tests = tests_data.get_sorted()           # ascending by test date

    # ── Build topic priority queue ────────────────────────────────────────────
    # Step 1: Collect weak topics that have an upcoming test (front-loaded).
    # We iterate tests in date order so the soonest test's topics come first.
    test_topics_ordered: list[str] = []
    seen_test_topics: set[str] = set()               # for O(1) dedup check

    for test in sorted_tests:
        for topic in test.topics:
            # Only include topics that are BOTH in this test AND in weak_topics.
            # Strong topics don't need emergency prep, so we skip them.
            if topic in profile.weak_topics and topic not in seen_test_topics:
                test_topics_ordered.append(topic)
                seen_test_topics.add(topic)

    # Step 2: Add remaining weak topics that have NO upcoming test.
    # These are appended after test-related topics — lower priority.
    remaining_topics = [t for t in profile.weak_topics if t not in seen_test_topics]

    # Final ordered queue: test-related topics first, then the rest.
    topic_queue = test_topics_ordered + remaining_topics

    # Edge case: student has no weak topics (all strong) → gentle revision of
    # strong topics, or a generic "General Revision" placeholder.
    if not topic_queue:
        topic_queue = profile.strong_topics or ["General Revision"]

    # ── Assign topics to days (round-robin) ──────────────────────────────────
    # We cycle through the topic_queue so every topic gets coverage even in
    # a long plan. E.g. 3 topics over 7 days → [T1, T2, T3, T1, T2, T3, T1].
    daily_plan: list[dict] = []

    for day_offset in range(days):
        plan_date = today + timedelta(days=day_offset)

        # Pick the topic for this day using modulo to cycle through the queue
        topic = topic_queue[day_offset % len(topic_queue)]

        # ── Find best study material for today's topic ────────────────────────
        # We retrieve only 1 material (limit=1) — the highest-scoring match.
        # limit=1 keeps the plan concise; the student can ask for more materials
        # via the recommend_study_material tool separately.
        mats = retriever.retrieve(
            query=f"{topic} study for CBSE class {profile.grade}",
            topic=topic,
            limit=1,
        )
        material_info = (
            # Happy path: material found → include its key details
            {"material_id": mats[0].material_id, "title": mats[0].title, "type": mats[0].type}
            if mats
            # Fallback: no material indexed for this topic → generic advice
            else {"material_id": None, "title": "No material found — search online", "type": "external"}
        )

        # ── Find any related upcoming test within the plan window ─────────────
        # If there's a test for today's topic within the next `days` days,
        # we attach its name so the student understands the urgency.
        # Only look forward (days >= 0) — not at past tests.
        related_test = next(
            (
                t for t in sorted_tests
                if topic in t.topics and 0 <= (t.date - plan_date).days <= days
            ),
            None,  # default: no related test found
        )

        # Build a human-readable reason the LLM can quote in its response
        reason = f"Focus on '{topic}' — a weak area"
        if related_test:
            days_to_test = (related_test.date - plan_date).days
            reason += f". Test '{related_test.test_name}' in {days_to_test} day(s) on {related_test.date}"

        daily_plan.append(
            {
                "day": day_offset + 1,               # 1-indexed (Day 1, Day 2, ...)
                "date": plan_date.isoformat(),        # e.g. "2025-07-15"
                "focus_topic": topic,                 # the topic to study this day
                "study_minutes": daily_minutes,       # how long to study
                "material": material_info,            # best material for today's topic
                "related_test": related_test.test_name if related_test else None,
                "reason": reason,                     # LLM-readable explanation
            }
        )

    # ── Build the final result dict ──────────────────────────────────────────
    result = {
        "status": "success",
        "student_id": student_id,
        "name": profile.name,
        "plan_duration_days": days,
        "daily_study_minutes": daily_minutes,
        "daily_plan": daily_plan,
        # topics_covered: unique topics in plan order (dict.fromkeys preserves order
        # while deduplicating, unlike set() which would scramble the order).
        "topics_covered": list(dict.fromkeys(d["focus_topic"] for d in daily_plan)),
    }

    log.info("tool.get_study_plan.done", student_id=student_id, days=days)
    return result
