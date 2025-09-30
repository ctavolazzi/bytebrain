"""
Standard design pattern implementations for the Ollama Benchmark application.

This module provides reusable design pattern implementations that can be
used throughout the application to maintain consistency and follow best practices.
"""

from typing import Any, Dict, Type, TypeVar, Generic, Optional, List, Callable
import asyncio
from functools import wraps

# [ANCHOR:71e3f9a0-6d8a-4f10-8c24-7a92ba2e5d81]
# Reason: Core Singleton pattern implementation for shared service instances
class Singleton:
    """
    A decorator that implements the Singleton pattern.

    This ensures only one instance of a class is created.

    Example:
        >>> @Singleton
        >>> class ConfigManager:
        >>>     def __init__(self):
        >>>         self.config = {}
        >>>
        >>> config1 = ConfigManager()
        >>> config2 = ConfigManager()
        >>> assert config1 is config2  # True
    """
    def __init__(self, cls):
        """Initialize the Singleton decorator."""
        self._cls = cls
        self._instance = None

    def __call__(self, *args, **kwargs):
        """Return the singleton instance."""
        if self._instance is None:
            self._instance = self._cls(*args, **kwargs)
        return self._instance

# Type variable for factory pattern
T = TypeVar('T')

# [ANCHOR:44a90c8f-6dd7-4d43-a717-a20db0d37c25]
# Reason: Factory pattern implementation for flexible object creation
class Factory(Generic[T]):
    """
    Generic Factory pattern implementation.

    Creates objects based on provided identifier and configuration.

    Example:
        >>> class Animal: pass
        >>> class Dog(Animal): pass
        >>> class Cat(Animal): pass
        >>>
        >>> animal_factory = Factory[Animal]()
        >>> animal_factory.register("dog", Dog)
        >>> animal_factory.register("cat", Cat)
        >>>
        >>> dog = animal_factory.create("dog")
    """
    def __init__(self):
        """Initialize an empty factory registry."""
        self._creators: Dict[str, Type[T]] = {}

    def register(self, type_id: str, creator: Type[T]) -> None:
        """
        Register a class with the factory.

        Args:
            type_id: Identifier for the class
            creator: The class to register
        """
        self._creators[type_id] = creator

    def create(self, type_id: str, *args, **kwargs) -> T:
        """
        Create an instance of the specified type.

        Args:
            type_id: Identifier for the class to create
            *args: Positional arguments to pass to the constructor
            **kwargs: Keyword arguments to pass to the constructor

        Returns:
            An instance of the requested type

        Raises:
            KeyError: If the requested type is not registered
        """
        creator = self._creators.get(type_id)
        if not creator:
            raise KeyError(f"Unknown type: {type_id}")
        return creator(*args, **kwargs)

    def get_registered_types(self) -> List[str]:
        """
        Get a list of all registered type identifiers.

        Returns:
            List of registered type identifiers
        """
        return list(self._creators.keys())

# [ANCHOR:d8c0d3c7-4b4c-44ed-8ce9-e8e74e2f7e3f]
# Reason: Observer pattern implementation for event-driven architecture
class EventEmitter:
    """
    Implementation of the Observer pattern for event-driven architecture.

    Allows components to subscribe to and emit events.

    Example:
        >>> emitter = EventEmitter()
        >>> emitter.on("data_ready", lambda data: print(f"Data is ready: {data}"))
        >>> emitter.emit("data_ready", "benchmark results")
    """
    def __init__(self):
        """Initialize an empty event registry."""
        self._events: Dict[str, List[Callable]] = {}

    def on(self, event: str, callback: Callable) -> None:
        """
        Register a callback for an event.

        Args:
            event: The event name to subscribe to
            callback: The function to call when the event is emitted
        """
        if event not in self._events:
            self._events[event] = []
        self._events[event].append(callback)

    def off(self, event: str, callback: Optional[Callable] = None) -> None:
        """
        Remove a callback from an event.

        Args:
            event: The event name
            callback: The callback to remove. If None, removes all callbacks for the event.
        """
        if event not in self._events:
            return

        if callback is None:
            self._events[event] = []
        else:
            self._events[event] = [cb for cb in self._events[event] if cb != callback]

    def emit(self, event: str, *args, **kwargs) -> None:
        """
        Emit an event with the provided arguments.

        Args:
            event: The event name to emit
            *args: Positional arguments to pass to callbacks
            **kwargs: Keyword arguments to pass to callbacks
        """
        if event not in self._events:
            return

        for callback in self._events[event]:
            callback(*args, **kwargs)

    async def emit_async(self, event: str, *args, **kwargs) -> None:
        """
        Emit an event asynchronously with the provided arguments.

        Args:
            event: The event name to emit
            *args: Positional arguments to pass to callbacks
            **kwargs: Keyword arguments to pass to callbacks
        """
        if event not in self._events:
            return

        await asyncio.gather(*[
            callback(*args, **kwargs)
            for callback in self._events[event]
            if asyncio.iscoroutinefunction(callback)
        ])

        # Also run synchronous callbacks
        for callback in self._events[event]:
            if not asyncio.iscoroutinefunction(callback):
                callback(*args, **kwargs)

# [ANCHOR:98d72f9e-0f1f-48c1-a9d1-ad8ae8731e2c]
# Reason: Strategy pattern implementation for interchangeable algorithms
class Strategy(Generic[T]):
    """
    Implementation of the Strategy pattern for interchangeable algorithms.

    Example:
        >>> class SortStrategy(Strategy[List[int]]):
        >>>     pass
        >>>
        >>> class QuickSort(SortStrategy):
        >>>     def execute(self, data: List[int]) -> List[int]:
        >>>         # Implementation
        >>>         return sorted(data)
        >>>
        >>> class Context:
        >>>     def __init__(self, strategy: SortStrategy):
        >>>         self.strategy = strategy
        >>>
        >>>     def sort_data(self, data: List[int]) -> List[int]:
        >>>         return self.strategy.execute(data)
    """
    def execute(self, *args, **kwargs) -> T:
        """
        Execute the strategy.

        This method should be implemented by concrete strategy classes.

        Args:
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            The result of the strategy execution
        """
        raise NotImplementedError("Strategy.execute must be implemented by subclasses")