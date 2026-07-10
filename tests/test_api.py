"""
API endpoint tests — tests FastAPI routes with a mocked orchestrator.
No Gemini API key required.
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock
from pathlib import Path

from fastapi.testclient import TestClient

from assistant.data.loader import DataStore


# ── App + client fixtures ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def store() -> DataStore:
    s = DataStore()
    s.load(data_dir=Path("data"))
    return s


@pytest.fixture(scope="module")
def test_client(store) -> TestClient:
    """Create a TestClient with a mocked orchestrator injected into app.state."""
    from assistant.main import app

    # Mock orchestrator that returns a canned response
    mock_orchestrator = MagicMock()
    mock_orchestrator.process_query = AsyncMock(
        return_value={
            "response": "Arjun, here are your weak topics: Algebra, Quadratic Equations.",
            "tools_called": ["get_weak_topics", "recommend_study_material"],
        }
    )

    # Override app.state before starting the client
    app.state.data_store = store
    app.state.orchestrator = mock_orchestrator

    with TestClient(app, raise_server_exceptions=True) as client:
        yield client


# ── GET /health ────────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200(self, test_client):
        response = test_client.get("/health")
        assert response.status_code == 200

    def test_health_has_status_ok(self, test_client):
        data = test_client.get("/health").json()
        assert data["status"] == "ok"

    def test_health_has_version(self, test_client):
        data = test_client.get("/health").json()
        assert "version" in data

    def test_health_has_llm_provider(self, test_client):
        data = test_client.get("/health").json()
        assert "llm_provider" in data

    def test_health_has_embedding_model(self, test_client):
        data = test_client.get("/health").json()
        assert "embedding_model" in data


# ── POST /chat ─────────────────────────────────────────────────────────────────

class TestChatEndpoint:
    def test_valid_request_returns_200(self, test_client):
        response = test_client.post(
            "/chat",
            json={"student_id": "S123", "query": "What are my weak topics?"},
        )
        assert response.status_code == 200

    def test_response_has_required_fields(self, test_client):
        data = test_client.post(
            "/chat",
            json={"student_id": "S123", "query": "Help me prepare for my test."},
        ).json()
        assert "student_id" in data
        assert "query" in data
        assert "response" in data
        assert "tools_called" in data

    def test_student_id_echoed_in_response(self, test_client):
        data = test_client.post(
            "/chat",
            json={"student_id": "S123", "query": "Algebra help"},
        ).json()
        assert data["student_id"] == "S123"

    def test_query_echoed_in_response(self, test_client):
        query = "Which topic should I study first?"
        data = test_client.post(
            "/chat",
            json={"student_id": "S123", "query": query},
        ).json()
        assert data["query"] == query

    def test_tools_called_is_list(self, test_client):
        data = test_client.post(
            "/chat",
            json={"student_id": "S123", "query": "Study plan for this week"},
        ).json()
        assert isinstance(data["tools_called"], list)

    def test_unknown_student_returns_404(self, test_client):
        response = test_client.post(
            "/chat",
            json={"student_id": "S999", "query": "Help me study"},
        )
        assert response.status_code == 404

    def test_empty_query_returns_422(self, test_client):
        response = test_client.post(
            "/chat",
            json={"student_id": "S123", "query": ""},
        )
        assert response.status_code == 422

    def test_missing_student_id_returns_422(self, test_client):
        response = test_client.post(
            "/chat",
            json={"query": "What should I study?"},
        )
        assert response.status_code == 422

    def test_missing_query_returns_422(self, test_client):
        response = test_client.post(
            "/chat",
            json={"student_id": "S123"},
        )
        assert response.status_code == 422

    def test_response_is_non_empty_string(self, test_client):
        data = test_client.post(
            "/chat",
            json={"student_id": "S123", "query": "I am weak in Algebra"},
        ).json()
        assert isinstance(data["response"], str)
        assert len(data["response"]) > 0
