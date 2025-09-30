"""
Tests for the benchmark API endpoints.

This module tests the API endpoints in the benchmark.py router,
verifying functionality, error handling, and logging.
"""

import pytest
import json
from unittest.mock import MagicMock, patch, AsyncMock
from fastapi.testclient import TestClient
from fastapi import FastAPI, Depends

from app.main import app
from app.api.benchmark import router as benchmark_router
from app.core.ollama_client import OllamaClient, OllamaError
from app.models.schemas import BenchmarkRequest, BenchmarkResponse

# Test client
@pytest.fixture
def client():
    """Create a FastAPI TestClient."""
    return TestClient(app)

# Mock OllamaClient
@pytest.fixture
def mock_ollama_client():
    """Mock OllamaClient for testing."""
    with patch("app.api.benchmark.get_ollama_client") as mock_get_client:
        client = MagicMock(spec=OllamaClient)
        mock_get_client.return_value = client
        yield client

# Mock benchmarking functions
@pytest.fixture
def mock_run_benchmarks():
    """Mock the run_benchmarks function."""
    with patch("app.api.benchmark.run_benchmarks") as mock_run:
        mock_run.return_value = {
            "id": "test-benchmark-123",
            "prompt": "Test prompt",
            "models": ["llama2", "mistral"],
            "results": [
                {
                    "model": "llama2",
                    "response": "Test response from llama2",
                    "time_taken": 1.5,
                    "tokens_per_second": 10.0
                },
                {
                    "model": "mistral",
                    "response": "Test response from mistral",
                    "time_taken": 1.2,
                    "tokens_per_second": 12.0
                }
            ],
            "created_at": "2023-03-06T12:00:00Z"
        }
        yield mock_run

@pytest.fixture
def mock_get_benchmark_history():
    """Mock the get_benchmark_history function."""
    with patch("app.api.benchmark.get_benchmark_history") as mock_history:
        mock_history.return_value = [
            {
                "id": "test-benchmark-123",
                "prompt": "Test prompt 1",
                "models": ["llama2"],
                "results": [
                    {
                        "model": "llama2",
                        "response": "Test response from llama2",
                        "time_taken": 1.5,
                        "tokens_per_second": 10.0
                    }
                ],
                "created_at": "2023-03-06T12:00:00Z"
            },
            {
                "id": "test-benchmark-456",
                "prompt": "Test prompt 2",
                "models": ["mistral"],
                "results": [
                    {
                        "model": "mistral",
                        "response": "Test response from mistral",
                        "time_taken": 1.2,
                        "tokens_per_second": 12.0
                    }
                ],
                "created_at": "2023-03-06T13:00:00Z"
            }
        ]
        yield mock_history

# Tests for benchmark API endpoints
def test_run_benchmark_success(client, mock_ollama_client, mock_run_benchmarks):
    """Test successful benchmark execution."""
    # Setup request data
    request_data = {
        "prompt": "Test prompt",
        "models": ["llama2", "mistral"]
    }

    # Make the request
    with patch("app.core.logger.get_logger") as mock_logger:
        logger_instance = MagicMock()
        mock_logger.return_value = logger_instance

        response = client.post("/api/benchmark/run", json=request_data)

        # Verify logging
        logger_instance.info.assert_any_call(f"Benchmark requested for models: {request_data['models']}")
        logger_instance.info.assert_any_call("Benchmark completed successfully")

    # Check response
    assert response.status_code == 200
    data = response.json()
    assert data["prompt"] == "Test prompt"
    assert len(data["results"]) == 2
    assert data["results"][0]["model"] == "llama2"
    assert data["results"][1]["model"] == "mistral"

def test_run_benchmark_empty_prompt(client, mock_ollama_client):
    """Test benchmark with empty prompt returns 400 error."""
    # Setup request data with empty prompt
    request_data = {
        "prompt": "   ",  # Just whitespace
        "models": ["llama2"]
    }

    # Make the request
    with patch("app.core.logger.get_logger") as mock_logger:
        logger_instance = MagicMock()
        mock_logger.return_value = logger_instance

        response = client.post("/api/benchmark/run", json=request_data)

        # Verify error logging
        logger_instance.error.assert_called()

    # Check response
    assert response.status_code == 400
    data = response.json()
    assert "Prompt cannot be empty" in data["detail"]

def test_run_benchmark_ollama_error(client, mock_ollama_client, mock_run_benchmarks):
    """Test benchmark with Ollama API error."""
    # Setup mock to raise an error
    mock_run_benchmarks.side_effect = OllamaError("Model not found", 404)

    # Setup request data
    request_data = {
        "prompt": "Test prompt",
        "models": ["nonexistent-model"]
    }

    # Make the request
    with patch("app.core.logger.get_logger") as mock_logger:
        logger_instance = MagicMock()
        mock_logger.return_value = logger_instance

        response = client.post("/api/benchmark/run", json=request_data)

        # Verify error logging
        logger_instance.error.assert_called()

    # Check response
    assert response.status_code == 404
    data = response.json()
    assert "Ollama API error" in data["detail"]
    assert "Model not found" in data["detail"]

def test_get_history(client, mock_get_benchmark_history):
    """Test getting benchmark history."""
    # Make the request
    with patch("app.core.logger.get_logger") as mock_logger:
        logger_instance = MagicMock()
        mock_logger.return_value = logger_instance

        response = client.get("/api/benchmark/history")

    # Check response
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert data[0]["id"] == "test-benchmark-123"
    assert data[1]["id"] == "test-benchmark-456"

def test_get_history_with_limit(client, mock_get_benchmark_history):
    """Test getting benchmark history with limit parameter."""
    # Make the request with limit=1
    response = client.get("/api/benchmark/history?limit=1")

    # Check that the mock was called with the limit parameter
    mock_get_benchmark_history.assert_called_with(subfolder="user_prompts", limit=1)

def test_get_benchmark_detail_success(client, mock_get_benchmark_history):
    """Test getting detailed benchmark results by ID."""
    # Make the request
    response = client.get("/api/benchmark/detail/test-benchmark-123")

    # Check response
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "test-benchmark-123"
    assert data["prompt"] == "Test prompt 1"
    assert len(data["results"]) == 1
    assert data["results"][0]["model"] == "llama2"

def test_get_benchmark_detail_not_found(client, mock_get_benchmark_history):
    """Test getting benchmark details for non-existent ID."""
    # Make the request with non-existent ID
    response = client.get("/api/benchmark/detail/nonexistent-id")

    # Check response
    assert response.status_code == 404
    data = response.json()
    assert "not found" in data["detail"]

def test_get_available_models(client, mock_ollama_client):
    """Test getting available models."""
    # Setup mock response
    mock_ollama_client.list_models = AsyncMock()
    mock_ollama_client.list_models.return_value = [
        {"name": "llama2", "modified_at": "2023-03-06T12:00:00Z"},
        {"name": "mistral", "modified_at": "2023-03-06T12:00:00Z"}
    ]

    # Make the request
    response = client.get("/api/benchmark/models")

    # Check response
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert len(data["models"]) == 2
    assert "llama2" in data["models"]
    assert "mistral" in data["models"]

def test_get_available_models_error(client, mock_ollama_client):
    """Test error handling when getting available models."""
    # Setup mock to raise an error
    mock_ollama_client.list_models = AsyncMock()
    mock_ollama_client.list_models.side_effect = OllamaError("Connection error", 500)

    # Make the request
    with patch("app.core.logger.get_logger") as mock_logger:
        logger_instance = MagicMock()
        mock_logger.return_value = logger_instance

        response = client.get("/api/benchmark/models")

        # Verify error logging
        logger_instance.error.assert_called()

    # Check response
    assert response.status_code == 500
    data = response.json()
    assert "Ollama API error" in data["detail"]
    assert "Connection error" in data["detail"]

if __name__ == "__main__":
    pytest.main(["-xvs", __file__])