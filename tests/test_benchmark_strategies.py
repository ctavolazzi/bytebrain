"""Tests for the benchmark strategy pattern implementations."""

import pytest
import asyncio
from unittest.mock import MagicMock, patch, AsyncMock
from typing import Dict, Any, List

from app.core.patterns import Factory
from app.core.benchmarking_strategies import (
    BenchmarkStrategy,
    BasicBenchmarkStrategy,
    DetailedBenchmarkStrategy,
    StreamingBenchmarkStrategy,
    BenchmarkStrategyFactory,
)
from app.models.schemas import BenchmarkResponse, ModelResult

class MockOllamaClient:
    """Mock Ollama client for testing."""

    async def list_models(self):
        return [
            {"name": "model1", "modified_at": "2023-01-01"},
            {"name": "model2", "modified_at": "2023-01-02"}
        ]

    async def generate(self, model, prompt, **kwargs):
        async def mock_generator():
            yield {"model": model, "response": "Test response", "total_duration": 0.5}
        return mock_generator()

    async def chat(self, model, messages, **kwargs):
        async def mock_generator():
            yield {"model": model, "message": {"role": "assistant", "content": "Test response"}, "total_duration": 0.5}
        return mock_generator()

@pytest.fixture
def mock_client():
    """Fixture to create a mock client."""
    return MockOllamaClient()

# Strategy Interface Tests
def test_benchmark_strategy_is_abstract():
    """Test that BenchmarkStrategy is an abstract class."""
    with pytest.raises(TypeError):
        BenchmarkStrategy()

# Basic Strategy Tests
@pytest.mark.asyncio
async def test_basic_strategy_execute(mock_client):
    """Test basic benchmark strategy execution."""
    strategy = BasicBenchmarkStrategy()
    models = ["model1", "model2"]
    prompt = "Test prompt"

    # Mock internal methods
    strategy._benchmark_model = AsyncMock(return_value=ModelResult(
        model="test_model",
        prompt="Test prompt",
        response="Test response",
        performance={"total_duration": 0.5}
    ))

    result = await strategy.execute(mock_client, models, prompt)

    # Assertions
    assert isinstance(result, BenchmarkResponse)
    assert len(result.results) == len(models)
    assert strategy._benchmark_model.call_count == len(models)
    for model in models:
        strategy._benchmark_model.assert_any_call(mock_client, model, prompt)

@pytest.mark.asyncio
async def test_basic_strategy_benchmark_model(mock_client):
    """Test the internal _benchmark_model method."""
    strategy = BasicBenchmarkStrategy()
    model = "model1"
    prompt = "Test prompt"

    result = await strategy._benchmark_model(mock_client, model, prompt)

    # Assertions
    assert isinstance(result, ModelResult)
    assert result.model == model
    assert result.prompt == prompt
    assert "response" in result.dict()
    assert "performance" in result.dict()
    assert "total_duration" in result.performance

# Detailed Strategy Tests
@pytest.mark.asyncio
async def test_detailed_strategy_execute(mock_client):
    """Test detailed benchmark strategy execution."""
    strategy = DetailedBenchmarkStrategy()
    models = ["model1", "model2"]
    prompt = "Test prompt"

    # Mock internal methods
    strategy._benchmark_model = AsyncMock(return_value=ModelResult(
        model="test_model",
        prompt="Test prompt",
        response="Test response",
        performance={"total_duration": 0.5, "memory_usage": 100}
    ))

    result = await strategy.execute(mock_client, models, prompt)

    # Assertions
    assert isinstance(result, BenchmarkResponse)
    assert len(result.results) == len(models)
    assert "system_info" in result.dict()
    assert strategy._benchmark_model.call_count == len(models)

@pytest.mark.asyncio
async def test_detailed_strategy_benchmark_model(mock_client):
    """Test the internal _benchmark_model method for detailed strategy."""
    strategy = DetailedBenchmarkStrategy()
    model = "model1"
    prompt = "Test prompt"

    result = await strategy._benchmark_model(mock_client, model, prompt)

    # Assertions
    assert isinstance(result, ModelResult)
    assert "memory_usage" in result.performance
    assert "cpu_percent" in result.performance

# Streaming Strategy Tests
@pytest.mark.asyncio
async def test_streaming_strategy_execute(mock_client):
    """Test streaming benchmark strategy execution."""
    strategy = StreamingBenchmarkStrategy()
    models = ["model1"]
    prompt = "Test prompt"

    # Mock internal methods
    strategy._benchmark_model = AsyncMock(return_value=ModelResult(
        model="test_model",
        prompt="Test prompt",
        response="Test response",
        performance={"total_duration": 0.5, "token_metrics": [{"token": "test", "time": 0.1}]}
    ))

    result = await strategy.execute(mock_client, models, prompt)

    # Assertions
    assert isinstance(result, BenchmarkResponse)
    assert len(result.results) == len(models)
    assert "token_metrics" in result.results[0].performance

@pytest.mark.asyncio
async def test_streaming_strategy_benchmark_model(mock_client):
    """Test the internal _benchmark_model method for streaming strategy."""
    strategy = StreamingBenchmarkStrategy()
    model = "model1"
    prompt = "Test prompt"

    result = await strategy._benchmark_model(mock_client, model, prompt)

    # Assertions
    assert isinstance(result, ModelResult)
    assert "token_metrics" in result.performance

# Factory Tests
def test_benchmark_strategy_factory_register():
    """Test that strategies can be registered with the factory."""
    factory = BenchmarkStrategyFactory

    # Clear existing registrations for testing
    factory._strategies = {}

    # Register strategies
    factory.register("basic", BasicBenchmarkStrategy)
    factory.register("detailed", DetailedBenchmarkStrategy)
    factory.register("streaming", StreamingBenchmarkStrategy)

    # Assertions
    assert "basic" in factory._strategies
    assert "detailed" in factory._strategies
    assert "streaming" in factory._strategies
    assert factory._strategies["basic"] == BasicBenchmarkStrategy

def test_benchmark_strategy_factory_create():
    """Test that the factory creates the correct strategy instances."""
    factory = BenchmarkStrategyFactory

    # Clear existing registrations for testing
    factory._strategies = {}

    # Register strategies
    factory.register("basic", BasicBenchmarkStrategy)
    factory.register("detailed", DetailedBenchmarkStrategy)
    factory.register("streaming", StreamingBenchmarkStrategy)

    # Create instances
    basic_strategy = factory.create("basic")
    detailed_strategy = factory.create("detailed")
    streaming_strategy = factory.create("streaming")

    # Assertions
    assert isinstance(basic_strategy, BasicBenchmarkStrategy)
    assert isinstance(detailed_strategy, DetailedBenchmarkStrategy)
    assert isinstance(streaming_strategy, StreamingBenchmarkStrategy)

def test_benchmark_strategy_factory_unknown_strategy():
    """Test that the factory raises an error for unknown strategies."""
    factory = BenchmarkStrategyFactory

    # Clear existing registrations for testing
    factory._strategies = {}

    # Register a strategy
    factory.register("basic", BasicBenchmarkStrategy)

    # Attempt to create an unknown strategy
    with pytest.raises(ValueError):
        factory.create("unknown")