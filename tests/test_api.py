"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for health endpoint."""

    def test_health_endpoint_exists(self, client):
        """Test that health endpoint exists."""
        response = client.get("/api/v1/health")
        assert response.status_code in [200, 503]

    def test_health_response_format(self, client):
        """Test health response format."""
        response = client.get("/api/v1/health")
        data = response.json()
        
        assert "status" in data
        assert "version" in data
        assert "timestamp" in data
        assert "components" in data


class TestRootEndpoint:
    """Tests for root endpoint."""

    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "name" in data
        assert "version" in data


class TestAskEndpoint:
    """Tests for ask endpoint."""

    def test_ask_endpoint_validation(self, client):
        """Test ask endpoint input validation."""
        # Test with empty question
        response = client.post(
            "/api/v1/ask",
            json={"question": ""},
        )
        assert response.status_code == 422  # Validation error

    def test_ask_endpoint_min_length(self, client):
        """Test ask endpoint minimum length."""
        response = client.post(
            "/api/v1/ask",
            json={"question": "Hi"},
        )
        assert response.status_code == 422  # Too short

    def test_ask_endpoint_max_length(self, client):
        """Test ask endpoint maximum length."""
        long_question = "a" * 1001
        response = client.post(
            "/api/v1/ask",
            json={"question": long_question},
        )
        assert response.status_code == 422  # Too long


class TestIndexInfoEndpoint:
    """Tests for index info endpoint."""

    def test_index_info_endpoint(self, client):
        """Test index info endpoint."""
        response = client.get("/api/v1/index/info")
        # May return 503 if index not loaded
        assert response.status_code in [200, 503]


class TestFeedbackEndpoint:
    """Tests for feedback endpoint."""

    def test_feedback_endpoint(self, client):
        """Test feedback endpoint."""
        response = client.post(
            "/api/v1/feedback",
            json={
                "question": "Test question?",
                "answer": "Test answer",
                "rating": 5,
            },
        )
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "received"

    def test_feedback_rating_validation(self, client):
        """Test feedback rating validation."""
        # Rating too low
        response = client.post(
            "/api/v1/feedback",
            json={
                "question": "Test?",
                "answer": "Answer",
                "rating": 0,
            },
        )
        assert response.status_code == 422

        # Rating too high
        response = client.post(
            "/api/v1/feedback",
            json={
                "question": "Test?",
                "answer": "Answer",
                "rating": 6,
            },
        )
        assert response.status_code == 422
