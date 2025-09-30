# Benchmark Strategy System

## Overview

The Benchmark Strategy system provides a flexible approach to running benchmarks against Ollama models with different levels of detail and analysis. It follows the Strategy and Factory design patterns to enable easy extension and customization of benchmarking functionality.

## Strategy Types

### Basic Benchmark Strategy

The Basic Benchmark Strategy collects minimal performance metrics, focusing on:

- Total response time
- Token count
- Tokens per second

This strategy is ideal for quick comparisons between models without detailed system monitoring.

```python
# Example API request
{
  "prompt": "Explain the theory of relativity",
  "models": ["llama3.1", "wizardlm2"],
  "benchmark_type": "basic"
}
```

### Detailed Benchmark Strategy

The Detailed Benchmark Strategy collects comprehensive performance metrics with system resource monitoring, including:

- Memory usage (peak and average)
- CPU usage (peak and average)
- Detailed time series metrics for both CPU and memory
- Token generation statistics

This strategy is useful for in-depth performance analysis and diagnosing system resource bottlenecks.

```python
# Example API request
{
  "prompt": "Explain the theory of relativity",
  "models": ["llama3.1", "wizardlm2"],
  "benchmark_type": "detailed"
}
```

### Streaming Benchmark Strategy

The Streaming Benchmark Strategy analyzes token-by-token generation, collecting metrics for each token:

- Per-token generation time
- Cumulative generation time
- Token analysis (slowest and fastest tokens)
- Timing patterns throughout generation

This strategy is valuable for understanding how different models generate text over time and identifying bottlenecks in the generation process.

```python
# Example API request
{
  "prompt": "Explain the theory of relativity",
  "models": ["llama3.1", "wizardlm2"],
  "benchmark_type": "streaming"
}
```

## Implementation Details

The benchmark strategy system consists of:

1. **Abstract Strategy Interface**: `BenchmarkStrategy` class defines the common interface.
2. **Concrete Strategy Classes**: `BasicBenchmarkStrategy`, `DetailedBenchmarkStrategy`, and `StreamingBenchmarkStrategy` implement different approaches.
3. **Factory Class**: `BenchmarkStrategyFactory` creates and manages strategy instances.

### Using the Factory

The factory allows dynamic selection of benchmark strategies:

```python
# Create a benchmark strategy
strategy = BenchmarkStrategyFactory.create("detailed")

# Execute the benchmark
results = await strategy.execute(client, models, prompt)
```

### Adding New Strategies

To add a new benchmark strategy:

1. Create a new class that inherits from `BenchmarkStrategy`
2. Implement the required `_benchmark_model` method
3. Register the strategy with the factory

```python
class CustomBenchmarkStrategy(BenchmarkStrategy):
    async def _benchmark_model(self, client, model, prompt, **kwargs):
        # Custom benchmarking implementation
        pass

# Register the new strategy
BenchmarkStrategyFactory.register("custom", CustomBenchmarkStrategy)
```

## API Integration

The benchmark API endpoint automatically selects the appropriate strategy based on the `benchmark_type` parameter in the request:

```http
POST /api/benchmark/run
Content-Type: application/json

{
  "prompt": "Explain the quantum computing challenges",
  "models": ["llama3", "falcon"],
  "benchmark_type": "detailed",
  "options": {
    "temperature": 0.7,
    "max_tokens": 500
  }
}
```

If an unknown strategy type is requested, the API will fallback to the "basic" strategy and log a warning.

## Performance Considerations

- **Basic Strategy**: Minimal overhead, suitable for most benchmarks
- **Detailed Strategy**: Additional overhead for system monitoring (~5-10%)
- **Streaming Strategy**: Moderate overhead for token analysis (~3-8%)

Choose the appropriate strategy based on your specific benchmarking needs and performance constraints.