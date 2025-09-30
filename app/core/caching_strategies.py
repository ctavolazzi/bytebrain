"""
Caching strategy implementations for the Benchmark application.

This module provides different caching strategies for storing and retrieving
benchmark results, following the Strategy design pattern.
"""

import time
import json
import hashlib
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Type, Union, List
from datetime import datetime, timedelta

from app.core.logger import get_logger

# [ANCHOR:c4d5e6f7-8a9b-4c5d-6e7f-8a9b0c1d2e3f]
# Reason: Core Strategy pattern implementation for caching approaches
class CacheStrategy(ABC):
    """
    Abstract base class defining the interface for all caching strategies.

    Strategies implement different approaches to caching benchmark results
    with varying persistence and performance characteristics.
    """

    def __init__(self, ttl: int = 3600):
        """
        Initialize the cache strategy.

        Args:
            ttl: Time-to-live for cache entries in seconds (default: 1 hour)
        """
        self.logger = get_logger("cache_strategy")
        self.ttl = ttl
        self.logger.info(f"Initialized {self.__class__.__name__} with TTL of {ttl} seconds")

    @abstractmethod
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a value from the cache.

        Args:
            key: The cache key

        Returns:
            The cached value or None if not found or expired
        """
        pass

    @abstractmethod
    def set(self, key: str, value: Dict[str, Any]) -> None:
        """
        Store a value in the cache.

        Args:
            key: The cache key
            value: The value to cache
        """
        pass

    @abstractmethod
    def delete(self, key: str) -> None:
        """
        Delete a value from the cache.

        Args:
            key: The cache key
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all cached values."""
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with statistics like hit count, miss count, etc.
        """
        pass

    def generate_key(self, prompt: str, models: List[str], benchmark_type: str, options: Dict[str, Any]) -> str:
        """
        Generate a cache key from benchmark parameters.

        Args:
            prompt: The benchmark prompt
            models: List of models to benchmark
            benchmark_type: Type of benchmark (basic, detailed, streaming)
            options: Additional options for the benchmark

        Returns:
            A string key uniquely identifying this benchmark request
        """
        # Sort models for consistent keys regardless of order
        sorted_models = sorted(models)

        # Sort options for consistent keys
        sorted_options = {k: options[k] for k in sorted(options.keys())} if options else {}

        # Create a string representation of the key components
        key_str = f"{prompt}:{','.join(sorted_models)}:{benchmark_type}:{json.dumps(sorted_options)}"

        # Hash the string to create a fixed-length key
        key_hash = hashlib.md5(key_str.encode()).hexdigest()

        self.logger.debug(f"Generated cache key: {key_hash} for benchmark request")
        return key_hash


class InMemoryCacheStrategy(CacheStrategy):
    """
    In-memory caching strategy using a Python dictionary.

    This strategy stores cache entries in memory with expiration times.
    """

    def __init__(self, ttl: int = 3600, max_size: int = 100):
        """
        Initialize the in-memory cache.

        Args:
            ttl: Time-to-live for cache entries in seconds (default: 1 hour)
            max_size: Maximum number of entries to keep in cache
        """
        super().__init__(ttl)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._timestamps: Dict[str, float] = {}
        self._max_size = max_size
        self._hits = 0
        self._misses = 0
        self.logger.info(f"Initialized in-memory cache with max size of {max_size} entries")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a value from the cache.

        Args:
            key: The cache key

        Returns:
            The cached value or None if not found or expired
        """
        if key in self._cache:
            # Check if the entry has expired
            timestamp = self._timestamps.get(key, 0)
            if time.time() - timestamp > self.ttl:
                self.logger.debug(f"Cache entry expired for key: {key}")
                self.delete(key)
                self._misses += 1
                return None

            self.logger.debug(f"Cache hit for key: {key}")
            self._hits += 1
            return self._cache[key]

        self.logger.debug(f"Cache miss for key: {key}")
        self._misses += 1
        return None

    def set(self, key: str, value: Dict[str, Any]) -> None:
        """
        Store a value in the cache.

        Args:
            key: The cache key
            value: The value to cache
        """
        # If cache is full, remove the oldest entry
        if len(self._cache) >= self._max_size and key not in self._cache:
            oldest_key = min(self._timestamps.items(), key=lambda x: x[1])[0]
            self.logger.debug(f"Cache full, removing oldest entry: {oldest_key}")
            self.delete(oldest_key)

        self._cache[key] = value
        self._timestamps[key] = time.time()
        self.logger.debug(f"Cached value for key: {key}")

    def delete(self, key: str) -> None:
        """
        Delete a value from the cache.

        Args:
            key: The cache key
        """
        if key in self._cache:
            del self._cache[key]
            del self._timestamps[key]
            self.logger.debug(f"Deleted cache entry for key: {key}")

    def clear(self) -> None:
        """Clear all cached values."""
        self._cache.clear()
        self._timestamps.clear()
        self.logger.info("Cache cleared")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with statistics like hit count, miss count, etc.
        """
        total_requests = self._hits + self._misses
        hit_rate = self._hits / total_requests if total_requests > 0 else 0

        return {
            "hits": self._hits,
            "misses": self._misses,
            "size": len(self._cache),
            "max_size": self._max_size,
            "hit_rate": hit_rate,
            "ttl": self.ttl
        }


class DiskCacheStrategy(CacheStrategy):
    """
    Disk-based caching strategy using the diskcache library.

    This strategy provides persistent caching with automatic expiration.
    """

    def __init__(self, ttl: int = 3600, cache_dir: str = ".cache/benchmarks"):
        """
        Initialize the disk cache.

        Args:
            ttl: Time-to-live for cache entries in seconds (default: 1 hour)
            cache_dir: Directory to store cache files
        """
        super().__init__(ttl)

        try:
            import diskcache
            self._cache = diskcache.Cache(cache_dir)
            self._stats = {"hits": 0, "misses": 0}
            self.logger.info(f"Initialized disk cache in directory: {cache_dir}")
        except ImportError:
            self.logger.error("diskcache library not available, falling back to in-memory cache")
            # Fall back to in-memory cache if diskcache is not available
            self._fallback = InMemoryCacheStrategy(ttl)
            self._using_fallback = True
        else:
            self._using_fallback = False

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a value from the cache.

        Args:
            key: The cache key

        Returns:
            The cached value or None if not found or expired
        """
        if self._using_fallback:
            return self._fallback.get(key)

        result = self._cache.get(key, default=None, expire_time=True)

        if result is None:
            self._stats["misses"] += 1
            self.logger.debug(f"Cache miss for key: {key}")
            return None

        value, timestamp = result

        # Check if expired manually (belt and suspenders)
        if timestamp and time.time() > timestamp:
            self._stats["misses"] += 1
            self.logger.debug(f"Cache entry expired for key: {key}")
            self.delete(key)
            return None

        self._stats["hits"] += 1
        self.logger.debug(f"Cache hit for key: {key}")
        return value

    def set(self, key: str, value: Dict[str, Any]) -> None:
        """
        Store a value in the cache.

        Args:
            key: The cache key
            value: The value to cache
        """
        if self._using_fallback:
            self._fallback.set(key, value)
            return

        # Calculate expiration time
        expire_time = int(time.time() + self.ttl)
        self._cache.set(key, value, expire=expire_time)
        self.logger.debug(f"Cached value for key: {key} with expiration at {datetime.fromtimestamp(expire_time)}")

    def delete(self, key: str) -> None:
        """
        Delete a value from the cache.

        Args:
            key: The cache key
        """
        if self._using_fallback:
            self._fallback.delete(key)
            return

        self._cache.delete(key)
        self.logger.debug(f"Deleted cache entry for key: {key}")

    def clear(self) -> None:
        """Clear all cached values."""
        if self._using_fallback:
            self._fallback.clear()
            return

        self._cache.clear()
        self.logger.info("Cache cleared")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with statistics like hit count, miss count, etc.
        """
        if self._using_fallback:
            stats = self._fallback.get_stats()
            stats["using_fallback"] = True
            return stats

        total_requests = self._stats["hits"] + self._stats["misses"]
        hit_rate = self._stats["hits"] / total_requests if total_requests > 0 else 0

        return {
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "size": len(self._cache),
            "hit_rate": hit_rate,
            "ttl": self.ttl,
            "using_fallback": False
        }


class CacheStrategyFactory:
    """
    Factory for creating cache strategy instances.

    This factory allows the application to select different caching strategies
    based on requirements and available dependencies.
    """

    # Registry of available strategies
    _strategies: Dict[str, Type[CacheStrategy]] = {}

    @classmethod
    def register(cls, strategy_type: str, strategy_class: Type[CacheStrategy]):
        """
        Register a strategy class with the factory.

        Args:
            strategy_type: Unique identifier for the strategy
            strategy_class: Class implementing the CacheStrategy interface
        """
        cls._strategies[strategy_type] = strategy_class

    @classmethod
    def create(cls, strategy_type: str, **kwargs) -> CacheStrategy:
        """
        Create a strategy instance based on the strategy type.

        Args:
            strategy_type: Identifier for the strategy to create
            **kwargs: Additional parameters for the strategy constructor

        Returns:
            Instance of the requested cache strategy

        Raises:
            ValueError: If the requested strategy type is not registered
        """
        if strategy_type not in cls._strategies:
            raise ValueError(f"Unknown strategy type: {strategy_type}")

        # Create and return a new instance of the strategy
        return cls._strategies[strategy_type](**kwargs)


# Register the default strategies
CacheStrategyFactory.register("memory", InMemoryCacheStrategy)
CacheStrategyFactory.register("disk", DiskCacheStrategy)