"""
Tests for OllamaClient implementation.

This module tests the Singleton pattern implementation, logging, and API functionality
of the OllamaClient class.
"""

import pytest
import json
from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import asyncio
from typing import Dict, Any, List

from app.core.ollama_client import OllamaClient, OllamaError
from app.core.patterns import Singleton
import app.core.logger as logger

# Test data
MOCK_MODELS = {
    "models": [
        {"name": "llama2", "modified_at": "2023-03-06T12:00:00Z", "size": 4000000000},
        {"name": "mistral", "modified_at": "2023-03-06T12:00:00Z", "size": 3500000000}
    ]
}

MOCK_CHAT_RESPONSE = {
    "model": "llama2",
    "created_at": "2023-03-06T12:00:00Z",
    "message": {"role": "assistant", "content": "This is a test response"},
    "done": True
}

MOCK_GENERATE_RESPONSE = {
    "model": "llama2",
    "created_at": "2023-03-06T12:00:00Z",
    "response": "This is a test response",
    "done": True,
    "total_duration": 1000000000,
    "load_duration": 100000000,
    "prompt_eval_count": 10,
    "prompt_eval_duration": 200000000,
    "eval_count": 20,
    "eval_duration": 700000000
}

# Test fixtures
@pytest.fixture
def mock_httpx_response():
    """Mock httpx response."""
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = MOCK_MODELS

    # For streaming responses
    async def mock_aiter_bytes():
        yield json.dumps(MOCK_GENERATE_RESPONSE).encode()

    mock_response.aiter_bytes = mock_aiter_bytes
    return mock_response

@pytest.fixture
def mock_httpx_client(mock_httpx_response):
    """Mock httpx client with predefined responses."""
    mock_client = MagicMock()

    # For context manager pattern
    mock_client.__aenter__.return_value = mock_httpx_response

    # For regular async methods
    mock_client.get.return_value = mock_httpx_response
    mock_client.post.return_value = mock_httpx_response

    # For stream context manager
    mock_client.stream.return_value.__aenter__.return_value = mock_httpx_response

    return mock_client

@pytest.fixture
def reset_singletons():
    """Reset all Singleton instances before and after each test."""
    # Store original __call__ methods
    original_calls = {}
    for cls_name, cls in Singleton.__subclasses__():
        original_calls[cls_name] = cls.__call__

    # Reset all Singleton instances
    for cls_name, cls in Singleton.__subclasses__():
        cls._instance = None

    yield

    # Reset again after test
    for cls_name, cls in Singleton.__subclasses__():
        cls._instance = None

# Tests for Singleton pattern
@pytest.mark.asyncio
async def test_ollama_client_singleton_pattern(reset_singletons):
    """Test that OllamaClient follows the Singleton pattern."""
    # Create first instance
    client1 = OllamaClient()

    # Create second instance
    client2 = OllamaClient()

    # Both should be the same instance
    assert client1 is client2

    # Both should have the same host
    assert client1.host == client2.host

    # Changing host on one should affect the other
    client1.host = "http://test.example.com:11434"
    assert client2.host == "http://test.example.com:11434"

@pytest.mark.asyncio
async def test_ollama_client_singleton_with_different_params(reset_singletons):
    """Test that OllamaClient Singleton uses the first initialization parameters."""
    # Create with default host
    client1 = OllamaClient()

    # Create with different host (should be ignored)
    client2 = OllamaClient(host="http://different.example.com:11434")

    # Both should be the same instance
    assert client1 is client2

    # Host should still be the first one
    assert client1.host == "http://localhost:11434"
    assert client2.host == "http://localhost:11434"

# Tests for API functionality
@pytest.mark.asyncio
@patch('httpx.AsyncClient')
async def test_list_models_success(mock_client_class, mock_httpx_client, mock_httpx_response):
    """Test successful model listing."""
    # Setup the mock
    mock_client_class.return_value = mock_httpx_client

    # Call the method
    client = OllamaClient()
    models = await client.list_models()

    # Check the result
    assert models == MOCK_MODELS["models"]
    assert len(models) == 2
    assert models[0]["name"] == "llama2"
    assert models[1]["name"] == "mistral"

@pytest.mark.asyncio
@patch('httpx.AsyncClient')
async def test_list_models_http_error(mock_client_class):
    """Test model listing with HTTP error."""
    # Setup the mock to raise an error
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "404 Not Found",
        request=MagicMock(),
        response=MagicMock(status_code=404)
    )
    mock_client.__aenter__.return_value = mock_response
    mock_client_class.return_value = mock_client

    # Call the method and check for error
    client = OllamaClient()
    with pytest.raises(OllamaError) as excinfo:
        await client.list_models()

    # Verify the error details
    assert "Ollama API HTTP error" in str(excinfo.value)
    assert excinfo.value.status_code == 404

@pytest.mark.asyncio
@patch('httpx.AsyncClient')
async def test_generate_success(mock_client_class, mock_httpx_client, mock_httpx_response):
    """Test successful generation."""
    # Setup the mock
    mock_client_class.return_value = mock_httpx_client

    # Call the method
    client = OllamaClient()
    responses = []
    async for response in client.generate("llama2", "Hello, world!"):
        responses.append(response)

    # Check the result
    assert len(responses) == 1
    assert responses[0] == MOCK_GENERATE_RESPONSE
    assert responses[0]["response"] == "This is a test response"

@pytest.mark.asyncio
@patch('httpx.AsyncClient')
async def test_chat_success(mock_client_class, mock_httpx_client, mock_httpx_response):
    """Test successful chat completion."""
    # Setup the mock
    mock_client_class.return_value = mock_httpx_client

    # Mock response for chat specifically
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()

    async def mock_aiter_bytes():
        yield json.dumps(MOCK_CHAT_RESPONSE).encode()

    mock_response.aiter_bytes = mock_aiter_bytes
    mock_httpx_client.stream.return_value.__aenter__.return_value = mock_response

    # Call the method
    client = OllamaClient()
    messages = [{"role": "user", "content": "Hello, world!"}]
    responses = []
    async for response in client.chat("llama2", messages):
        responses.append(response)

    # Check the result
    assert len(responses) == 1
    assert responses[0] == MOCK_CHAT_RESPONSE
    assert responses[0]["message"]["content"] == "This is a test response"

# Tests for logging functionality
@pytest.mark.asyncio
@patch('app.core.logger.get_logger')
@patch('httpx.AsyncClient')
async def test_client_logging(mock_client_class, mock_logger, mock_httpx_client, mock_httpx_response):
    """Test that client operations are properly logged."""
    # Setup the mocks
    mock_client_class.return_value = mock_httpx_client
    logger_instance = MagicMock()
    mock_logger.return_value = logger_instance

    # Create client and call method
    client = OllamaClient()
    await client.list_models()

    # Verify logging
    logger_instance.info.assert_any_call("Initializing OllamaClient with host: http://localhost:11434")
    logger_instance.info.assert_any_call("Fetching list of available models from http://localhost:11434/api/tags")
    logger_instance.info.assert_any_call("Successfully retrieved 2 models")

# Tests for error handling
@pytest.mark.asyncio
@patch('httpx.AsyncClient')
async def test_ollama_error_attributes(mock_client_class):
    """Test that OllamaError correctly captures status code and message."""
    # Create an error
    error = OllamaError("Test error message", 403)

    # Check attributes
    assert error.message == "Test error message"
    assert error.status_code == 403
    assert str(error) == "Test error message"

@pytest.mark.asyncio
@patch('httpx.AsyncClient')
async def test_generate_with_request_id(mock_client_class, mock_httpx_client, mock_httpx_response):
    """Test that request_id is properly used in generate method."""
    # Setup the mocks
    mock_client_class.return_value = mock_httpx_client

    # Call with specific request ID
    client = OllamaClient()
    request_id = "test-request-123"

    with patch('app.core.logger.get_logger') as mock_logger:
        logger_instance = MagicMock()
        mock_logger.return_value = logger_instance

        responses = []
        async for response in client.generate("llama2", "Hello, world!", request_id=request_id):
            responses.append(response)

        # Verify request ID was used
        mock_logger.assert_any_call("ollama_client", request_id)

if __name__ == "__main__":
    pytest.main(["-xvs", __file__])
