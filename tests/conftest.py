"""
Shared pytest fixtures for all tests.

Loads a real DataStore from the project's data/ directory so tests
use actual sample data (no mocks for data loading).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from assistant.data.loader import DataStore
from assistant.retrieval.hybrid import HybridRetriever
from assistant.retrieval.semantic import SemanticIndex

# Point at the project-level data/ folder regardless of where pytest is run
DATA_DIR = Path(__file__).parent.parent / "data"


@pytest.fixture(scope="session")
def data_store() -> DataStore:
    """Real DataStore loaded from the sample JSON files."""
    store = DataStore()
    store.load(DATA_DIR)
    return store


@pytest.fixture(scope="session")
def semantic_index(data_store: DataStore) -> SemanticIndex:
    """
    SemanticIndex pre-built from sample materials.
    NOTE: requires a valid GEMINI_API_KEY in the environment.
    Skip these tests if the key is not set (CI-friendly).
    """
    index = SemanticIndex()
    retriever = HybridRetriever(data_store, index)
    retriever.build_index()
    return index


@pytest.fixture(scope="session")
def hybrid_retriever(data_store: DataStore, semantic_index: SemanticIndex) -> HybridRetriever:
    return HybridRetriever(data_store, semantic_index)
