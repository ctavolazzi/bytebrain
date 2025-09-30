# Benchmark Caching System

## Overview

The Benchmark Caching System provides a strategy-based approach to caching benchmark results, improving performance by reusing previous results for identical benchmark requests. It follows the Strategy and Factory design patterns to enable easy extension and customization of caching behavior.

## Cache Strategy Types

### In-Memory Cache Strategy

The In-Memory Cache Strategy stores benchmark results in memory using Python dictionaries with automatic expiration:

- Fast access with minimal overhead
- Configurable Time-To-Live (TTL) for cache entries
- Automatic eviction of oldest entries when size limit is reached
- All cache entries are lost when the application restarts

This strategy is ideal for development environments and scenarios where persistence is not required.

```python
# Example configuration
cache_service = CacheService.get_instance("memory", ttl=1800, max_size=200)
```

### Disk Cache Strategy

The Disk Cache Strategy stores benchmark results on disk using the `diskcache` library, providing persistence between application restarts:

- Persistent storage that survives application restarts
- Configurable cache directory location
- Automatic fallback to in-memory cache if `diskcache` is not available
- Slightly higher overhead compared to in-memory caching

This strategy is suitable for production environments where cache persistence is important.

```python
# Example configuration
cache_service = CacheService.get_instance("disk", ttl=3600, cache_dir="/tmp/benchmark_cache")
```

## Implementation Details

The caching system consists of:

1. **Abstract Strategy Interface**: `CacheStrategy` class defines the common caching interface
2. **Concrete Strategy Classes**: `InMemoryCacheStrategy` and `DiskCacheStrategy` implement different caching approaches
3. **Factory Class**: `CacheStrategyFactory` creates and manages cache strategy instances
4. **Service Layer**: `CacheService` provides a unified interface following the Singleton pattern

### Using the Cache Service

The cache service simplifies accessing and managing the cache:

```python
# Get the cache service (uses Singleton pattern)
cache_service = CacheService.get_instance()

# Check for cached result
cached_result = cache_service.get_cached_result(prompt, models, benchmark_type, options)
if cached_result:
    return cached_result

# Run benchmark and cache result
result = run_benchmark(...)
cache_service.cache_result(prompt, models, benchmark_type, options, result)
```

### Adding New Cache Strategies

To add a new cache strategy:

1. Create a new class that inherits from `CacheStrategy`
2. Implement the required methods (`get`, `set`, `delete`, `clear`, `get_stats`)
3. Register the strategy with the factory

```python
class RedisCacheStrategy(CacheStrategy):
    # Implementation of Redis-based caching

# Register the new strategy
CacheStrategyFactory.register("redis", RedisCacheStrategy)
```

## API Integration

The benchmark API endpoint automatically checks the cache before running benchmarks:

```http
POST /api/benchmark/run
Content-Type: application/json

{
  "prompt": "Explain quantum computing",
  "models": ["llama3", "falcon"],
  "benchmark_type": "basic",
  "options": {
    "temperature": 0.7
  }
}
```

To bypass the cache and force a new benchmark, add the `skip_cache` query parameter:

```
POST /api/benchmark/run?skip_cache=true
```

### Cache Management Endpoints

The API provides endpoints for managing the cache:

#### Get Cache Statistics
```
GET /api/benchmark/cache/stats
```

Response:
```json
{
  "timestamp": 1709768547.123,
  "stats": {
    "hits": 42,
    "misses": 18,
    "size": 60,
    "hit_rate": 0.7,
    "ttl": 3600
  }
}
```

#### Clear Cache
```
POST /api/benchmark/cache/clear
```

Response:
```json
{
  "status": "success",
  "message": "Cache cleared successfully"
}
```

## Configuration

The caching system can be configured using environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `BENCHMARK_CACHE_TYPE` | Cache strategy to use (`memory` or `disk`) | `memory` |
| `BENCHMARK_CACHE_TTL` | Time-to-live for cache entries in seconds | `3600` (1 hour) |

## Performance Considerations

- **In-Memory Strategy**: Minimal overhead, but limited by available memory
- **Disk Strategy**: Higher overhead (3-8%) but provides persistence

Choose the appropriate strategy based on your specific caching needs and performance constraints.