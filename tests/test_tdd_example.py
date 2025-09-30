"""
Example test file demonstrating Test-Driven Development approach.

This file shows how to write tests first before implementing functionality,
following the TDD methodology required by the project standards.
"""

import pytest
import uuid
from pathlib import Path
import sys

# Add the root directory to the path for imports
sys.path.append(str(Path(__file__).parent.parent))

from app.core.logger import get_logger, generate_request_id
from app.core.patterns import Singleton, Factory, EventEmitter, Strategy

# [ANCHOR:a3b2c1d0-e4f5-6a7b-8c9d-0e1f2a3b4c5d]
# Reason: Core test suite for logging functionality
class TestLogging:
    """Test suite for the logging functionality."""

    def test_get_logger_returns_logger_with_correct_name(self):
        """Test that get_logger returns a logger with the expected name."""
        # Arrange
        module_name = "test_module"
        expected_name = f"ollama_benchmark.{module_name}"

        # Act
        logger = get_logger(module_name)

        # Assert
        assert logger.name == expected_name

    def test_get_logger_with_request_id_adds_filter(self):
        """Test that get_logger with request_id adds a RequestIdFilter."""
        # Arrange
        module_name = "test_module"
        request_id = "test-request-id"

        # Act
        logger = get_logger(module_name, request_id)

        # Assert - verify filter is added (implementation detail)
        has_request_id_filter = any(
            hasattr(f, "request_id") and f.request_id == request_id
            for f in logger.filters
        )
        assert has_request_id_filter

    def test_generate_request_id_returns_uuid(self):
        """Test that generate_request_id returns a valid UUID string."""
        # Act
        request_id = generate_request_id()

        # Assert
        try:
            uuid_obj = uuid.UUID(request_id)
            assert str(uuid_obj) == request_id
        except ValueError:
            pytest.fail("generate_request_id did not return a valid UUID")

class TestSingleton:
    """Test suite for the Singleton pattern implementation."""

    def test_singleton_returns_same_instance(self):
        """Test that Singleton decorator ensures only one instance is created."""
        # Arrange
        @Singleton
        class TestClass:
            def __init__(self):
                self.value = id(self)

        # Act
        instance1 = TestClass()
        instance2 = TestClass()

        # Assert
        assert instance1 is instance2
        assert instance1.value == instance2.value

class TestFactory:
    """Test suite for the Factory pattern implementation."""

    def test_factory_creates_registered_types(self):
        """Test that Factory can create instances of registered types."""
        # Arrange
        class Animal:
            pass

        class Dog(Animal):
            def speak(self):
                return "Woof"

        class Cat(Animal):
            def speak(self):
                return "Meow"

        factory = Factory[Animal]()
        factory.register("dog", Dog)
        factory.register("cat", Cat)

        # Act
        dog = factory.create("dog")
        cat = factory.create("cat")

        # Assert
        assert isinstance(dog, Dog)
        assert isinstance(cat, Cat)
        assert dog.speak() == "Woof"
        assert cat.speak() == "Meow"

    def test_factory_raises_error_for_unknown_type(self):
        """Test that Factory raises KeyError for unknown types."""
        # Arrange
        factory = Factory[object]()

        # Act & Assert
        with pytest.raises(KeyError):
            factory.create("unknown")

class TestEventEmitter:
    """Test suite for the EventEmitter (Observer pattern) implementation."""

    def test_event_emitter_calls_registered_callbacks(self):
        """Test that EventEmitter calls registered callbacks when events are emitted."""
        # Arrange
        emitter = EventEmitter()
        call_count = 0
        data_received = None

        def callback(data):
            nonlocal call_count, data_received
            call_count += 1
            data_received = data

        emitter.on("test_event", callback)

        # Act
        test_data = {"key": "value"}
        emitter.emit("test_event", test_data)

        # Assert
        assert call_count == 1
        assert data_received == test_data

    def test_event_emitter_handles_multiple_callbacks(self):
        """Test that EventEmitter handles multiple callbacks for the same event."""
        # Arrange
        emitter = EventEmitter()
        results = []

        def callback1(data):
            results.append(f"callback1: {data}")

        def callback2(data):
            results.append(f"callback2: {data}")

        emitter.on("test_event", callback1)
        emitter.on("test_event", callback2)

        # Act
        emitter.emit("test_event", "test_data")

        # Assert
        assert len(results) == 2
        assert "callback1: test_data" in results
        assert "callback2: test_data" in results

class TestStrategy:
    """Test suite for the Strategy pattern implementation."""

    def test_strategy_pattern_allows_interchangeable_algorithms(self):
        """Test that Strategy pattern allows interchangeable algorithms."""
        # Arrange
        class SortStrategy(Strategy[list]):
            pass

        class AscendingSort(SortStrategy):
            def execute(self, data):
                return sorted(data)

        class DescendingSort(SortStrategy):
            def execute(self, data):
                return sorted(data, reverse=True)

        class Sorter:
            def __init__(self, strategy):
                self.strategy = strategy

            def sort(self, data):
                return self.strategy.execute(data)

        # Act
        asc_sorter = Sorter(AscendingSort())
        desc_sorter = Sorter(DescendingSort())
        data = [3, 1, 4, 1, 5, 9, 2, 6]

        # Assert
        assert asc_sorter.sort(data) == [1, 1, 2, 3, 4, 5, 6, 9]
        assert desc_sorter.sort(data) == [9, 6, 5, 4, 3, 2, 1, 1]