"""
tests — Retrieval layer (SemanticIndex + HybridRetriever).

IMPORTANT: These tests call the Gemini Embeddings API and require a valid
GEMINI_API_KEY.  They are automatically skipped if the key is not set.
"""
from __future__ import annotations

import os

import pytest

from assistant.data.loader import DataStore
from assistant.retrieval.hybrid import HybridRetriever
from assistant.retrieval.semantic import SemanticIndex

# Skip all tests in this module if no API key is available
pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set — skipping embedding tests",
)


class TestSemanticIndex:
    def test_index_is_ready_after_build(self, semantic_index: SemanticIndex) -> None:
        assert semantic_index.is_ready

    def test_document_count_matches_catalog(
        self, data_store: DataStore, semantic_index: SemanticIndex
    ) -> None:
        catalog = data_store.get_materials()
        assert semantic_index.document_count == len(catalog.materials)

    def test_exact_topic_search(self, semantic_index: SemanticIndex) -> None:
        results = semantic_index.search("Algebra revision notes")
        assert len(results) > 0
        topics = [r["topic"] for r in results]
        assert "Algebra" in topics, f"Expected Algebra in results, got: {topics}"

    def test_fuzzy_query_algebra(self, semantic_index: SemanticIndex) -> None:
        """Fuzzy query without the exact word should still find Algebra material."""
        results = semantic_index.search("I need help with algebraic expressions and variables")
        assert len(results) > 0
        assert results[0]["_score"] >= 0.0

    def test_quadratic_query(self, semantic_index: SemanticIndex) -> None:
        results = semantic_index.search("quadratic equations problem solving")
        topics = [r["topic"] for r in results]
        assert "Quadratic Equations" in topics

    def test_optics_query(self, semantic_index: SemanticIndex) -> None:
        results = semantic_index.search("reflection refraction mirrors lenses physics")
        topics = [r["topic"] for r in results]
        assert "Light - Reflection and Refraction" in topics

    def test_threshold_filters_low_scores(self, semantic_index: SemanticIndex) -> None:
        """Completely unrelated query should return nothing above threshold."""
        results = semantic_index.search("best pasta recipe carbonara", threshold=0.7)
        assert len(results) == 0

    def test_results_have_score_field(self, semantic_index: SemanticIndex) -> None:
        results = semantic_index.search("mathematics study help")
        for r in results:
            assert "_score" in r
            assert 0.0 <= r["_score"] <= 1.0

    def test_top_k_respected(self, semantic_index: SemanticIndex) -> None:
        results = semantic_index.search("study material", top_k=2)
        assert len(results) <= 2

    def test_empty_index_returns_empty(self) -> None:
        empty_index = SemanticIndex()
        results = empty_index.search("algebra help")
        assert results == []


class TestHybridRetriever:
    def test_structured_filter_exact_topic(self, hybrid_retriever: HybridRetriever) -> None:
        results = hybrid_retriever.retrieve(query="algebra help", topic="Algebra", limit=5)
        assert len(results) > 0
        # Structured results should come first and have method="structured"
        assert results[0].retrieval_method == "structured"
        assert results[0].topic == "Algebra"

    def test_structured_filter_gives_score_1(self, hybrid_retriever: HybridRetriever) -> None:
        results = hybrid_retriever.retrieve(query="algebra", topic="Algebra", limit=5)
        structured = [r for r in results if r.retrieval_method == "structured"]
        assert all(r.relevance_score == 1.0 for r in structured)

    def test_semantic_fallback_without_topic(self, hybrid_retriever: HybridRetriever) -> None:
        results = hybrid_retriever.retrieve(
            query="I struggle with quadratic equations", topic=None, limit=5
        )
        assert len(results) > 0

    def test_no_duplicate_material_ids(self, hybrid_retriever: HybridRetriever) -> None:
        results = hybrid_retriever.retrieve(query="algebra equations", topic="Algebra", limit=10)
        ids = [r.material_id for r in results]
        assert len(ids) == len(set(ids)), "Duplicate material IDs in results"

    def test_limit_respected(self, hybrid_retriever: HybridRetriever) -> None:
        results = hybrid_retriever.retrieve(query="mathematics", limit=2)
        assert len(results) <= 2

    def test_results_sorted_by_score(self, hybrid_retriever: HybridRetriever) -> None:
        results = hybrid_retriever.retrieve(query="quadratic problem", limit=5)
        scores = [r.relevance_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_reason_field_populated(self, hybrid_retriever: HybridRetriever) -> None:
        results = hybrid_retriever.retrieve(query="algebra", topic="Algebra", limit=3)
        for r in results:
            assert r.reason and len(r.reason) > 0

    def test_maths_test_prep_query(self, hybrid_retriever: HybridRetriever) -> None:
        """Simulates: 'I have a Maths test coming up. Help me prepare.'"""
        results = hybrid_retriever.retrieve(
            query="I have a Maths test. Help me prepare for Algebra and Quadratic Equations",
            limit=5,
        )
        topics = [r.topic for r in results]
        assert "Algebra" in topics or "Quadratic Equations" in topics

    def test_week_study_query(self, hybrid_retriever: HybridRetriever) -> None:
        """Simulates: 'What should I study this week?'"""
        results = hybrid_retriever.retrieve(
            query="What should I study this week for my upcoming tests?",
            limit=5,
        )
        assert len(results) > 0
