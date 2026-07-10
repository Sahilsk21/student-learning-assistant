"""
Tool: recommend_study_material

Uses the HybridRetriever to find the most relevant study materials for a
student query. Supports three retrieval modes:

  Mode 1 — Explicit topic  : structured exact-match + semantic re-ranking
            e.g. topic="Algebra"
  Mode 2 — Free-form query : pure semantic search via Gemini embeddings
            e.g. query="step-by-step quadratic formula explanation"
  Mode 3 — No args         : retrieve materials for ALL weak topics
            Used when the student asks "what should I study?" without
            specifying a topic. Materials are spread across weak topics
            with deduplication.

Called by the agent whenever the student asks for:
  - "What resources should I use for Algebra?"
  - "Find me a video on quadratic equations."
  - "What materials do you recommend?"
"""
from __future__ import annotations

from assistant.data.loader import DataStore, StudentNotFoundError
from assistant.logging_config import get_logger
from assistant.retrieval.hybrid import HybridRetriever

# Module-level structured logger
log = get_logger(__name__)


def recommend_study_material(
    student_id: str,
    data_store: DataStore,
    retriever: HybridRetriever,
    topic: str | None = None,
    query: str | None = None,
    limit: int = 5,
) -> dict:
    """
    Recommend study materials using hybrid semantic + structured retrieval.

    Decision logic:
      1. If `topic` is given  → pass to HybridRetriever with exact-match + semantic.
         The retriever will rank exact-topic matches first (score = 1.0), then
         add semantically similar materials to fill up to `limit`.
      2. If only `query` is given → pure semantic search using Gemini embeddings.
      3. If neither is given → iterate over all weak topics and collect materials
         for each, deduplicating across topics.  The `per_topic` limit ensures
         materials are distributed evenly across all weak topics.

    Args:
        student_id:  The student's unique identifier.
        data_store:  Application DataStore (loaded from JSON at startup).
        retriever:   Pre-built HybridRetriever (FAISS index + DataStore).
        topic:       Optional exact topic name (e.g. 'Algebra').
        query:       Optional free-form natural language search string.
        limit:       Maximum number of recommendations to return (default 5).

    Returns:
        A dict containing:
          - status          : "success" or "error"
          - student_id      : echoed back
          - name            : student's full name
          - topic_filter    : the topic used (if any)
          - query_used      : the semantic search query used
          - recommendations : list of material dicts sorted by relevance_score
          - total_found     : how many materials were found
    """
    log.info(
        "tool.recommend_study_material.called",
        student_id=student_id,
        topic=topic,
        query=query,
        limit=limit,
    )

    # ── Validate student exists ───────────────────────────────────────────────
    # We only need the profile here — for grade/board context in the query string
    # and to get the list of weak topics when no explicit topic is supplied.
    try:
        profile = data_store.get_profile(student_id)
    except StudentNotFoundError as exc:
        return {"status": "error", "message": str(exc), "student_id": student_id}

    # ── Choose retrieval strategy ────────────────────────────────────────────
    if topic:
        # Strategy 1: Explicit topic — build a rich search query that includes
        # the student's grade/board so the semantic component finds materials
        # appropriate for their curriculum level (e.g. CBSE Class 10).
        search_query = query or f"{topic} study materials for CBSE class {profile.grade}"
        recs = retriever.retrieve(query=search_query, topic=topic, limit=limit)

    elif query:
        # Strategy 2: Free-form query — pure semantic search, no topic filter.
        # The caller provides the full search intent as natural language.
        recs = retriever.retrieve(query=query, limit=limit)

    else:
        # Strategy 3: No topic or query — collect materials for ALL weak topics.
        # We spread the `limit` evenly across weak topics (at least 1 per topic).
        # `seen` deduplicates materials that appear in multiple topics' results.
        seen: set[str] = set()
        recs = []
        per_topic = max(1, limit // max(len(profile.weak_topics), 1))

        for weak_topic in profile.weak_topics:
            # Build a topic-specific query for semantic matching
            topic_recs = retriever.retrieve(
                query=f"{weak_topic} revision for CBSE class {profile.grade}",
                topic=weak_topic,
                limit=per_topic,
            )
            for r in topic_recs:
                # Only add if not already seen (materials can appear in multiple topics)
                if r.material_id not in seen:
                    recs.append(r)
                    seen.add(r.material_id)

        # Trim to overall limit after collecting across all topics
        recs = recs[:limit]

    # ── Serialise recommendations for the LLM ────────────────────────────────
    # MaterialRecommendation objects are converted to plain dicts because the
    # ToolRegistry will JSON-serialise this entire result and inject it into
    # the Gemini conversation as a function_response Part.
    recommendations = [
        {
            "material_id": r.material_id,              # e.g. "M101"
            "topic": r.topic,                          # e.g. "Algebra"
            "subject": r.subject,                      # e.g. "Mathematics"
            "title": r.title,                          # human-readable title
            "type": r.type,                            # e.g. "Notes", "Video", "Practice"
            "difficulty": r.difficulty,                # e.g. "beginner", "intermediate"
            "estimated_duration_minutes": r.estimated_duration_minutes,
            "description": r.description,             # one-line description of the content
            "relevance_score": r.relevance_score,     # 0.0–1.0; 1.0 = exact topic match
            "retrieval_method": r.retrieval_method,   # "structured", "semantic", or "hybrid"
            "reason": r.reason,                       # human-readable explanation for the LLM
        }
        for r in recs
    ]

    result = {
        "status": "success",
        "student_id": student_id,
        "name": profile.name,
        "topic_filter": topic,
        # Record the effective query so the LLM can reference it if needed
        "query_used": query or (f"weak topics: {profile.weak_topics}" if not topic else None),
        "recommendations": recommendations,
        "total_found": len(recommendations),
    }

    log.info(
        "tool.recommend_study_material.done",
        student_id=student_id,
        topic=topic,
        found=len(recommendations),
    )
    return result
