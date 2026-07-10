"""
Quick smoke test script for Phase 1 + Phase 2.
Run this directly (no pytest) to verify the foundation before running full tests.

Usage:
    .venv/bin/python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from assistant.data.loader import DataStore
from assistant.logging_config import configure_logging, get_logger

configure_logging()
log = get_logger("smoke_test")


def test_phase1_data_loading() -> None:
    log.info("phase1.start", test="data_loading")
    store = DataStore()
    store.load(Path("data"))

    profile = store.get_profile("S123")
    log.info("phase1.profile_ok", name=profile.name, weak_topics=profile.weak_topics)

    perf = store.get_performance("S123")
    math_score = perf.get_score("Mathematics")
    log.info("phase1.performance_ok", math_score=math_score)

    tests = store.get_tests("S123")
    upcoming = tests.get_sorted()
    log.info("phase1.tests_ok", upcoming_count=len(upcoming))

    catalog = store.get_materials()
    log.info("phase1.materials_ok", material_count=len(catalog.materials))
    log.info("phase1.PASSED ✅")
    return store


def test_phase2_retrieval(store: DataStore) -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        log.warning("phase2.SKIPPED ⚠️", reason="GEMINI_API_KEY not set")
        return

    log.info("phase2.start", test="retrieval")
    from assistant.retrieval.hybrid import HybridRetriever
    from assistant.retrieval.semantic import SemanticIndex

    index = SemanticIndex()
    retriever = HybridRetriever(store, index)
    retriever.build_index()

    log.info("phase2.index_built", doc_count=index.document_count)

    # Test 1: structured filter
    results = retriever.retrieve("algebra help", topic="Algebra", limit=3)
    log.info("phase2.structured_filter", n=len(results), top=results[0].title if results else None)

    # Test 2: fuzzy semantic search
    results = retriever.retrieve("I am weak in quadratic equations", limit=3)
    log.info("phase2.semantic_search", n=len(results), top=results[0].title if results else None)

    # Test 3: maths test prep
    results = retriever.retrieve("I have a Maths test coming up. Help me prepare.", limit=5)
    log.info("phase2.test_prep_query", n=len(results), topics=[r.topic for r in results])

    log.info("phase2.PASSED ✅")


if __name__ == "__main__":
    store = test_phase1_data_loading()
    test_phase2_retrieval(store)
