"""
Cache service for benchmark results.

This module provides a service for caching benchmark results
using the strategy pattern for different caching approaches.
"""

from typing import Dict, Any, Optional, List
import os

from app.core.logger import get_logger
from app.core.caching_strategies import CacheStrategy, CacheStrategyFactory
from app.models.schemas import BenchmarkResponse

# [ANCHOR:d5e6f7a8-9b0c-1d2e-3f4a-5b6c7d8e9f0a]
# Reason: Singleton service for caching benchmark results
class CacheService:
    """
    Service for caching benchmark results.

    This class provides a unified interface for caching benchmark results
    using different cache strategies. It implements the Singleton pattern
    to ensure only one instance exists.
    """

    _instance = None

    @classmethod
    def get_instance(cls, strategy_type: str = None, **kwargs) -> 'CacheService':
        """
        Get or create the singleton instance of the cache service.

        Args:
            strategy_type: Type of cache strategy to use (memory, disk)
            **kwargs: Additional parameters for the cache strategy

        Returns:
            The singleton CacheService instance
        """
        if cls._instance is None:
            cls._instance = cls(strategy_type, **kwargs)
        return cls._instance

    def __init__(self, strategy_type: str = None, **kwargs):
        """
        Initialize the cache service.

        Args:
            strategy_type: Type of cache strategy to use (memory, disk)
            **kwargs: Additional parameters for the cache strategy
        """
        # Use the environment variable, or default to 'memory'
        cache_type = strategy_type or os.environ.get('BENCHMARK_CACHE_TYPE', 'memory')

        # Get cache TTL from environment or use default (1 hour)
        ttl = int(os.environ.get('BENCHMARK_CACHE_TTL', 3600))

        self.logger = get_logger("cache_service")
        self.logger.info(f"Initializing cache service with strategy: {cache_type}, TTL: {ttl}")

        try:
            # Create the cache strategy
            self.strategy = CacheStrategyFactory.create(cache_type, ttl=ttl, **kwargs)
        except ValueError as e:
            self.logger.warning(f"Unknown cache strategy: {cache_type}, falling back to 'memory'")
            self.strategy = CacheStrategyFactory.create("memory", ttl=ttl, **kwargs)

    def get_cached_result(self, prompt: str, models: List[str], benchmark_type: str,
                        options: Dict[str, Any]) -> Optional[BenchmarkResponse]:
        """
        Get a cached benchmark result.

        Args:
            prompt: The benchmark prompt
            models: List of models to benchmark
            benchmark_type: Type of benchmark (basic, detailed, streaming)
            options: Additional options for the benchmark

        Returns:
            Cached BenchmarkResponse or None if not found
        """
        # Generate a cache key
        key = self.strategy.generate_key(prompt, models, benchmark_type, options)

        # Try to get the result from cache
        result = self.strategy.get(key)

        if result:
            self.logger.info(f"Cache hit for benchmark with key: {key}")
            return BenchmarkResponse(**result)

        self.logger.info(f"Cache miss for benchmark with key: {key}")
        return None

    def cache_result(self, prompt: str, models: List[str], benchmark_type: str,
                    options: Dict[str, Any], result: BenchmarkResponse) -> None:
        """
        Cache a benchmark result.

        Args:
            prompt: The benchmark prompt
            models: List of models to benchmark
            benchmark_type: Type of benchmark (basic, detailed, streaming)
            options: Additional options for the benchmark
            result: The benchmark result to cache
        """
        # Generate a cache key
        key = self.strategy.generate_key(prompt, models, benchmark_type, options)

        # Cache the result
        self.strategy.set(key, result.dict())
        self.logger.info(f"Cached benchmark result with key: {key}")

    def clear_cache(self) -> None:
        """Clear all cached benchmark results."""
        self.strategy.clear()
        self.logger.info("Cleared all cached benchmark results")

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        return self.strategy.get_stats()

    def invalidate(self, model: str = None) -> None:
        """
        Invalidate cache entries for a specific model.

        This is a simple implementation that clears the entire cache
        when a model is updated. A more sophisticated implementation
        would only clear entries for the specified model.

        Args:
            model: Model name to invalidate cache for
        """
        # For now, just clear the entire cache
        # A more sophisticated implementation would selectively clear
        # only entries containing the specified model
        self.clear_cache()
        self.logger.info(f"Invalidated cache for model: {model}")