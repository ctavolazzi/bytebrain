"""
Test utilities to support TDD practices in the Ollama Benchmark application.

This module provides common test fixtures, helpers, and utilities
to make writing tests faster and more consistent.
"""

import pytest
import os
import uuid
import time
from typing import Dict, Any, List, Callable, Optional
from pathlib import Path
import sys

# Add parent directories to path
root_dir = Path(__file__).parent.parent.parent
sys.path.append(str(root_dir))

# Import application modules
from app.core.logger import get_logger

# Configure test logger
test_logger = get_logger("tests", f"test-{uuid.uuid4()}")

@pytest.fixture
def unique_id() -> str:
    """Fixture that provides a unique ID for test isolation."""
    return str(uuid.uuid4())

@pytest.fixture
def test_client():
    """
    Fixture that provides a test client for the FastAPI application.

    This fixture initializes and returns a TestClient configured
    to work with the Ollama Benchmark API.

    Returns:
        TestClient: A configured test client
    """
    # Delay imports to avoid circular dependencies
    from fastapi.testclient import TestClient
    from app.main import app

    # Return a test client
    client = TestClient(app)
    return client

@pytest.fixture
def mock_ollama_client():
    """
    Fixture that provides a mock Ollama client for testing.

    This fixture creates a mock that can be used to simulate
    Ollama API responses without making actual API calls.

    Returns:
        MagicMock: A configured mock Ollama client
    """
    from unittest.mock import MagicMock

    # Create mock client
    mock_client = MagicMock()

    # Configure default behaviors
    mock_client.generate.return_value = {
        "model": "test-model",
        "created_at": time.time(),
        "response": "This is a test response from the mock Ollama client.",
        "done": True,
        "total_duration": 1000000000,  # 1 second in nanoseconds
        "load_duration": 100000000,    # 0.1 seconds in nanoseconds
        "prompt_eval_count": 10,
        "prompt_eval_duration": 200000000,  # 0.2 seconds in nanoseconds
        "eval_count": 20,
        "eval_duration": 700000000  # 0.7 seconds in nanoseconds
    }

    return mock_client

@pytest.fixture
def sample_benchmark_data() -> Dict[str, Any]:
    """
    Fixture that provides sample benchmark data for testing.

    Returns:
        Dict[str, Any]: Sample benchmark data structure
    """
    return {
        "prompt": "Explain how machine learning works in simple terms.",
        "models": ["llama2", "mistral"],
        "parameters": {
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 500
        },
        "results": [
            {
                "model": "llama2",
                "response": "Machine learning is like teaching a computer by showing it examples...",
                "time_taken": 2.5,
                "tokens_per_second": 10.5,
                "total_tokens": 120,
                "load_time": 0.8
            },
            {
                "model": "mistral",
                "response": "Machine learning is a way for computers to learn patterns from data...",
                "time_taken": 1.8,
                "tokens_per_second": 14.2,
                "total_tokens": 110,
                "load_time": 0.6
            }
        ],
        "created_at": "2023-03-06T12:34:56Z",
        "id": "benchmark-0001"
    }

# [ANCHOR:b1e2d3c4-f5a6-b7c8-d9e0-f1a2b3c4d5e6]
# Reason: Test utility for timing function execution
def time_execution(func: Callable, *args, **kwargs) -> Dict[str, Any]:
    """
    Time the execution of a function.

    Args:
        func: The function to time
        *args: Positional arguments to pass to the function
        **kwargs: Keyword arguments to pass to the function

    Returns:
        Dict[str, Any]: Dictionary containing the result and timing information

    Example:
        >>> result = time_execution(benchmark_model, "llama2", "Hello world")
        >>> print(f"Execution time: {result['execution_time']} seconds")
    """
    start_time = time.time()
    try:
        result = func(*args, **kwargs)
        success = True
    except Exception as e:
        result = e
        success = False
    end_time = time.time()

    return {
        "success": success,
        "result": result,
        "execution_time": end_time - start_time
    }

def assert_response_structure(data: Dict[str, Any], expected_keys: List[str]) -> None:
    """
    Assert that a response contains all expected keys.

    Args:
        data: The response data to check
        expected_keys: List of keys that should be present

    Raises:
        AssertionError: If any expected key is missing
    """
    for key in expected_keys:
        assert key in data, f"Expected key '{key}' not found in response"