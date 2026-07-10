"""
Hybrid Retriever — combines semantic search with structured filtering.

Retrieval priority:
  1. Structured filter  — if `topic` is explicitly provided, exact-match first.
  2. Semantic search    — embed the query and rank by Gemini cosine similarity.
  3. Combination        — merge de-duplicated results, structured results first.

This gives exact matches highest priority while still catching fuzzy queries
like "help me with quadratic stuff" even without an explicit topic.
"""
from __future__ import annotations

from assistant.data.loader import DataStore
from assistant.logging_config import get_logger
from assistant.models.materials import MaterialRecommendation, StudyMaterial
from assistant.retrieval.semantic import SemanticIndex

log = get_logger(__name__)


class HybridRetriever:
    """
    Retrieve study materials using a hybrid of structured + semantic search.

    Args:
        data_store: Application DataStore instance.
        index:      Pre-built SemanticIndex instance.
    """

    def __init__(self, data_store: DataStore, index: SemanticIndex) -> None:
        self._store = data_store
        self._index = index

    def build_index(self) -> None:
        """Build the semantic index from the study materials catalog."""
        catalog = self._store.get_materials()
        documents = [
            {
                "material_id": m.material_id,
                "topic": m.topic,
                "subject": m.subject,
                "title": m.title,
                "type": m.type,
                "difficulty": m.difficulty,
                "estimated_duration_minutes": m.estimated_duration_minutes,
                "description": m.description,
                # The text we embed — rich enough for semantic matching
                "search_text": (
                    f"{m.topic}: {m.title}. {m.description}"
                ),
            }
            for m in catalog.materials
        ]
        self._index.build(documents, text_key="search_text")
        log.info("hybrid_retriever.index_built", n_materials=len(documents))

    # ── Main retrieval method ─────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        topic: str | None = None,
        limit: int = 5,
    ) -> list[MaterialRecommendation]:
        """
        Retrieve the most relevant study materials for a query.

        Args:
            query:  Natural language query (e.g., "I'm struggling with quadratics").
            topic:  Optional explicit topic name for structured pre-filtering.
            limit:  Maximum number of results to return.

        Returns:
            Ranked list of MaterialRecommendation objects.
        """
        structured_ids: set[str] = set()
        results: list[MaterialRecommendation] = []

        # ── Step 1: Structured exact-match filter ─────────────────────────────
        if topic:
            structured = self._structured_filter(topic)
            for mat in structured[:limit]:
                rec = self._to_recommendation(
                    mat,
                    score=1.0,
                    method="structured",
                    reason=f"Exact match on topic: '{topic}'",
                )
                results.append(rec)
                structured_ids.add(mat.material_id)
            log.debug(
                "hybrid_retriever.structured_results",
                topic=topic,
                count=len(structured),
            )

        # ── Step 2: Semantic search ───────────────────────────────────────────
        if self._index.is_ready:
            semantic_hits = self._index.search(query, top_k=limit * 2)
            for hit in semantic_hits:
                if hit["material_id"] in structured_ids:
                    continue  # already included from structured filter
                mat = self._dict_to_material(hit)
                rec = self._to_recommendation(
                    mat,
                    score=hit["_score"],
                    method="semantic" if not topic else "hybrid",
                    reason=(
                        f"Semantically similar to your query"
                        + (f" (topic: {mat.topic})" if not topic else "")
                    ),
                )
                results.append(rec)
        else:
            log.warning("hybrid_retriever.semantic_unavailable", reason="index not built")

        # ── Step 3: Sort by score, truncate ──────────────────────────────────
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        return results[:limit]

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _structured_filter(self, topic: str) -> list[StudyMaterial]:
        """Return materials whose topic exactly matches (case-insensitive)."""
        catalog = self._store.get_materials()
        return catalog.get_by_topic(topic)

    @staticmethod
    def _to_recommendation(
        mat: StudyMaterial,
        score: float,
        method: str,
        reason: str,
    ) -> MaterialRecommendation:
        return MaterialRecommendation(
            material_id=mat.material_id,
            topic=mat.topic,
            subject=mat.subject,
            title=mat.title,
            type=mat.type,
            difficulty=mat.difficulty,
            estimated_duration_minutes=mat.estimated_duration_minutes,
            description=mat.description,
            relevance_score=round(score, 4),
            retrieval_method=method,
            reason=reason,
        )

    @staticmethod
    def _dict_to_material(d: dict) -> StudyMaterial:
        """Convert a FAISS search result dict back into a StudyMaterial."""
        return StudyMaterial(
            material_id=d["material_id"],
            topic=d["topic"],
            subject=d["subject"],
            title=d["title"],
            type=d["type"],
            difficulty=d["difficulty"],
            estimated_duration_minutes=d["estimated_duration_minutes"],
            description=d["description"],
        )
