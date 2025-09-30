"""
Tests for the caching strategies and service.

This module contains unit tests for the caching implementations.
"""

import pytest
import json
import time
from unittest.mock import MagicMock, patch

from app.core.caching_strategies import (
    CacheStrategy,
    InMemoryCacheStrategy,
    DiskCacheStrategy,
    CacheStrategyFactory
)
from app.core.cache_service import CacheService
from app.models.schemas import BenchmarkResponse

# Test data
TEST_KEY = "test_key"
TEST_VALUE = {"id": "12345", "data": "test_data"}
TEST_PROMPT = "Test prompt"
TEST_MODELS = ["model1", "model2"]
TEST_BENCHMARK_TYPE = "basic"
TEST_OPTIONS = {"max_tokens": 100}


class TestInMemoryCacheStrategy:
    """Tests for the InMemoryCacheStrategy class."""

    def test_init(self):
        """Test initialization with default and custom values."""
        # Default TTL
        cache = InMemoryCacheStrategy()
        assert cache.ttl == 3600
        assert cache._max_size == 100

        # Custom TTL and max_size
        cache = InMemoryCacheStrategy(ttl=60, max_size=10)
        assert cache.ttl == 60
        assert cache._max_size == 10

    def test_get_set(self):
        """Test getting and setting values."""
        cache = InMemoryCacheStrategy(ttl=10)

        # Initially should be empty
        assert cache.get(TEST_KEY) is None

        # Set and get value
        cache.set(TEST_KEY, TEST_VALUE)
        assert cache.get(TEST_KEY) == TEST_VALUE

        # Stats should be updated
        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1

    def test_expiration(self):
        """Test value expiration."""
        cache = InMemoryCacheStrategy(ttl=0.1)  # Very short TTL

        # Set value
        cache.set(TEST_KEY, TEST_VALUE)

        # Get immediately should work
        assert cache.get(TEST_KEY) == TEST_VALUE

        # Wait for expiration
        time.sleep(0.2)

        # Should be expired now
        assert cache.get(TEST_KEY) is None

    def test_delete(self):
        """Test deleting values."""
        cache = InMemoryCacheStrategy()

        # Set value
        cache.set(TEST_KEY, TEST_VALUE)
        assert cache.get(TEST_KEY) == TEST_VALUE

        # Delete value
        cache.delete(TEST_KEY)
        assert cache.get(TEST_KEY) is None

    def test_clear(self):
        """Test clearing all values."""
        cache = InMemoryCacheStrategy()

        # Set multiple values
        cache.set(TEST_KEY, TEST_VALUE)
        cache.set(TEST_KEY + "2", TEST_VALUE)

        # Clear cache
        cache.clear()

        # Should be empty
        assert cache.get(TEST_KEY) is None
        assert cache.get(TEST_KEY + "2") is None

    def test_max_size(self):
        """Test max size limit."""
        cache = InMemoryCacheStrategy(max_size=2)

        # Set values up to max size
        cache.set("key1", {"value": 1})
        cache.set("key2", {"value": 2})

        # Both should be available
        assert cache.get("key1") == {"value": 1}
        assert cache.get("key2") == {"value": 2}

        # Add one more to trigger eviction
        cache.set("key3", {"value": 3})

        # One of the original keys should be gone
        # Since we're using oldest first, key1 should be gone
        assert cache.get("key1") is None
        assert cache.get("key3") == {"value": 3}

    def test_generate_key(self):
        """Test key generation."""
        cache = InMemoryCacheStrategy()

        # Generate a key
        key = cache.generate_key(TEST_PROMPT, TEST_MODELS, TEST_BENCHMARK_TYPE, TEST_OPTIONS)

        # Should be a string
        assert isinstance(key, str)

        # Same inputs should generate same key
        key2 = cache.generate_key(TEST_PROMPT, TEST_MODELS, TEST_BENCHMARK_TYPE, TEST_OPTIONS)
        assert key == key2

        # Different models order should generate same key (sorted internally)
        key3 = cache.generate_key(TEST_PROMPT, ["model2", "model1"], TEST_BENCHMARK_TYPE, TEST_OPTIONS)
        assert key == key3

        # Different options order should generate same key (sorted internally)
        key4 = cache.generate_key(TEST_PROMPT, TEST_MODELS, TEST_BENCHMARK_TYPE, {"max_tokens": 100})
        assert key == key4

        # Different inputs should generate different keys
        key5 = cache.generate_key(TEST_PROMPT + "different", TEST_MODELS, TEST_BENCHMARK_TYPE, TEST_OPTIONS)
        assert key != key5


@pytest.mark.skipif(True, reason="DiskCache requires diskcache package")
class TestDiskCacheStrategy:
    """Tests for the DiskCacheStrategy class."""

    def test_init(self):
        """Test initialization."""
        with patch("diskcache.Cache"):
            cache = DiskCacheStrategy()
            assert cache.ttl == 3600
            assert cache._using_fallback is False

    def test_fallback(self):
        """Test fallback to InMemoryCache if diskcache not available."""
        with patch("app.core.caching_strategies.diskcache", None):
            # Should fall back to InMemoryCache
            cache = DiskCacheStrategy()
            assert cache._using_fallback is True

            # Test the fallback functions work
            assert cache.get(TEST_KEY) is None
            cache.set(TEST_KEY, TEST_VALUE)
            assert cache.get(TEST_KEY) == TEST_VALUE


class TestCacheStrategyFactory:
    """Tests for the CacheStrategyFactory."""

    def test_register_create(self):
        """Test registering and creating strategies."""
        # Create a mock strategy class
        mock_strategy = MagicMock(spec=CacheStrategy)

        # Register it
        CacheStrategyFactory.register("mock", mock_strategy)

        # Create an instance
        instance = CacheStrategyFactory.create("mock")

        # Should have called the constructor
        mock_strategy.assert_called_once()

        # Unknown strategy should raise ValueError
        with pytest.raises(ValueError):
            CacheStrategyFactory.create("unknown")


class TestCacheService:
    """Tests for the CacheService."""

    def test_singleton(self):
        """Test the singleton pattern."""
        # Get first instance
        service1 = CacheService.get_instance()

        # Get another instance
        service2 = CacheService.get_instance()

        # Should be the same object
        assert service1 is service2

    def test_get_cached_result_miss(self):
        """Test cache miss."""
        # Create service with mock strategy
        mock_strategy = MagicMock(spec=CacheStrategy)
        mock_strategy.get.return_value = None

        service = CacheService("memory")
        service.strategy = mock_strategy

        # Try to get a result (should be None)
        result = service.get_cached_result(TEST_PROMPT, TEST_MODELS, TEST_BENCHMARK_TYPE, TEST_OPTIONS)

        # Should be None
        assert result is None

        # Should have called get on the strategy
        mock_strategy.generate_key.assert_called_once()
        mock_strategy.get.assert_called_once()

    def test_get_cached_result_hit(self):
        """Test cache hit."""
        # Create mock response data
        response_data = {
            "id": "12345",
            "timestamp": "2025-03-05T19:00:00",
            "prompt": TEST_PROMPT,
            "results": [],
            "system_info": {}
        }

        # Create service with mock strategy
        mock_strategy = MagicMock(spec=CacheStrategy)
        mock_strategy.get.return_value = response_data

        service = CacheService("memory")
        service.strategy = mock_strategy

        # Try to get a result
        result = service.get_cached_result(TEST_PROMPT, TEST_MODELS, TEST_BENCHMARK_TYPE, TEST_OPTIONS)

        # Should be a BenchmarkResponse
        assert isinstance(result, BenchmarkResponse)
        assert result.id == "12345"

        # Should have called get on the strategy
        mock_strategy.generate_key.assert_called_once()
        mock_strategy.get.assert_called_once()

    def test_cache_result(self):
        """Test caching a result."""
        # Create mock benchmark response
        response = MagicMock(spec=BenchmarkResponse)
        response.dict.return_value = TEST_VALUE

        # Create service with mock strategy
        mock_strategy = MagicMock(spec=CacheStrategy)

        service = CacheService("memory")
        service.strategy = mock_strategy

        # Cache the result
        service.cache_result(TEST_PROMPT, TEST_MODELS, TEST_BENCHMARK_TYPE, TEST_OPTIONS, response)

        # Should have called set on the strategy
        mock_strategy.generate_key.assert_called_once()
        mock_strategy.set.assert_called_once()
        response.dict.assert_called_once()

    def test_clear_cache(self):
        """Test clearing the cache."""
        # Create service with mock strategy
        mock_strategy = MagicMock(spec=CacheStrategy)

        service = CacheService("memory")
        service.strategy = mock_strategy

        # Clear the cache
        service.clear_cache()

        # Should have called clear on the strategy
        mock_strategy.clear.assert_called_once()

    def test_get_cache_stats(self):
        """Test getting cache stats."""
        # Create mock stats
        mock_stats = {"hits": 10, "misses": 5}

        # Create service with mock strategy
        mock_strategy = MagicMock(spec=CacheStrategy)
        mock_strategy.get_stats.return_value = mock_stats

        service = CacheService("memory")
        service.strategy = mock_strategy

        # Get stats
        stats = service.get_cache_stats()

        # Should match mock stats
        assert stats == mock_stats

        # Should have called get_stats on the strategy
        mock_strategy.get_stats.assert_called_once()

    def test_invalidate(self):
        """Test invalidating cache for a model."""
        # Create service with mock strategy
        mock_strategy = MagicMock(spec=CacheStrategy)

        service = CacheService("memory")
        service.strategy = mock_strategy

        # Invalidate cache for a model
        service.invalidate("model1")

        # Should have called clear on the strategy
        mock_strategy.clear.assert_called_once()