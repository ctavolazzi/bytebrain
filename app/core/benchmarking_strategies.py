"""
Benchmark strategy implementations for the Ollama Benchmark application.

This module provides different benchmarking strategies that can be selected
based on the level of detail and type of analysis required.
"""

import time
import asyncio
import uuid
from datetime import datetime
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Type, AsyncGenerator

import psutil
from app.core.logger import get_logger, generate_request_id, log_execution_time
from app.core.ollama_client import OllamaClient
from app.models.schemas import BenchmarkResponse, ModelResult, SystemInfo, PerformanceMetrics
from app.core.benchmarking import get_system_info, get_performance_metrics

# [ANCHOR:b1d3e7f0-9c8a-4b2b-88ac-98c6f4b7e9d1]
# Reason: Core Strategy pattern implementation for benchmarking approaches
class BenchmarkStrategy(ABC):
    """
    Abstract base class defining the interface for all benchmark strategies.

    Strategies implement different benchmarking approaches with varying levels
    of detail and performance metrics collection.
    """

    def __init__(self):
        """Initialize the benchmark strategy."""
        self.logger = get_logger("benchmark_strategy")
        self.request_id = generate_request_id()

    @abstractmethod
    async def _benchmark_model(self, client: OllamaClient, model: str, prompt: str, **kwargs) -> ModelResult:
        """
        Benchmark a specific model with the given prompt.

        Args:
            client: OllamaClient instance
            model: Name of the model to benchmark
            prompt: Prompt to send to the model
            **kwargs: Additional parameters for the benchmark

        Returns:
            ModelResult instance with benchmark results
        """
        pass

    @log_execution_time
    async def execute(self, client: OllamaClient, models: List[str], prompt: str, **kwargs) -> BenchmarkResponse:
        """
        Execute the benchmark strategy on multiple models.

        Args:
            client: OllamaClient instance
            models: List of model names to benchmark
            prompt: Prompt to send to the models
            **kwargs: Additional parameters for the benchmark

        Returns:
            BenchmarkResponse with results for all models
        """
        self.logger.info(f"Executing benchmark with strategy {self.__class__.__name__} for models: {models}")

        # Create a unique benchmark ID
        benchmark_id = str(uuid.uuid4())

        # Parallelize the benchmark execution
        tasks = [self._benchmark_model(client, model, prompt, **kwargs) for model in models]
        results = await asyncio.gather(*tasks)

        # Create the benchmark response
        timestamp = datetime.now().isoformat()
        response = BenchmarkResponse(
            id=benchmark_id,
            timestamp=timestamp,
            prompt=prompt,
            results=results,
            system_info=SystemInfo(**get_system_info())
        )

        self.logger.info(f"Benchmark {benchmark_id} completed for {len(models)} models")
        return response


class BasicBenchmarkStrategy(BenchmarkStrategy):
    """
    Basic benchmark strategy that collects minimal performance metrics.

    This strategy focuses on response time, token generation rate,
    and basic response characteristics.
    """

    @log_execution_time
    async def _benchmark_model(self, client: OllamaClient, model: str, prompt: str, **kwargs) -> ModelResult:
        """
        Benchmark a model with basic metrics.

        Args:
            client: OllamaClient instance
            model: Name of the model to benchmark
            prompt: Prompt to send to the model
            **kwargs: Additional parameters for the benchmark

        Returns:
            ModelResult with basic performance metrics
        """
        self.logger.info(f"Running basic benchmark for model: {model}")

        start_time = time.time()
        response_text = ""
        token_count = 0

        # Generate the response
        async for chunk in client.generate(model, prompt, stream=True, request_id=self.request_id, **kwargs):
            if "response" in chunk:
                response_text += chunk["response"]

            if "eval_count" in chunk:
                token_count = chunk["eval_count"]

        # Calculate performance metrics
        end_time = time.time()
        total_duration = end_time - start_time
        tokens_per_second = token_count / total_duration if total_duration > 0 else 0

        performance = {
            "total_duration": total_duration,
            "token_count": token_count,
            "tokens_per_second": tokens_per_second
        }

        self.logger.info(f"Basic benchmark completed for {model}: {token_count} tokens in {total_duration:.2f}s")

        return ModelResult(
            model=model,
            prompt=prompt,
            response=response_text,
            performance=performance
        )


class DetailedBenchmarkStrategy(BenchmarkStrategy):
    """
    Detailed benchmark strategy that collects comprehensive performance metrics.

    This strategy monitors system resource usage during model execution
    and provides in-depth performance analysis.
    """

    @log_execution_time
    async def _benchmark_model(self, client: OllamaClient, model: str, prompt: str, **kwargs) -> ModelResult:
        """
        Benchmark a model with detailed system monitoring.

        Args:
            client: OllamaClient instance
            model: Name of the model to benchmark
            prompt: Prompt to send to the model
            **kwargs: Additional parameters for the benchmark

        Returns:
            ModelResult with comprehensive performance metrics
        """
        self.logger.info(f"Running detailed benchmark for model: {model}")

        # Create shared metrics dictionary for monitoring thread
        metrics = {
            "peak_memory": 0,
            "peak_cpu": 0,
            "samples": []
        }

        # Set up monitoring
        stop_monitoring = asyncio.Event()
        monitor_task = asyncio.create_task(self._monitor_system(stop_monitoring, metrics))

        # Run the model
        start_time = time.time()
        response_text = ""
        token_count = 0

        try:
            async for chunk in client.generate(model, prompt, stream=True, request_id=self.request_id, **kwargs):
                if "response" in chunk:
                    response_text += chunk["response"]

                if "eval_count" in chunk:
                    token_count = chunk["eval_count"]
        finally:
            # Stop monitoring
            stop_monitoring.set()
            await monitor_task

        # Calculate performance metrics
        end_time = time.time()
        total_duration = end_time - start_time
        tokens_per_second = token_count / total_duration if total_duration > 0 else 0

        performance = {
            "total_duration": total_duration,
            "token_count": token_count,
            "tokens_per_second": tokens_per_second,
            "peak_memory_percent": metrics["peak_memory"],
            "memory_usage": metrics["peak_memory"] * psutil.virtual_memory().total / 100 / (1024 * 1024),  # MB
            "cpu_percent": metrics["peak_cpu"],
            "metrics_samples": metrics["samples"]
        }

        self.logger.info(f"Detailed benchmark completed for {model}: {token_count} tokens in {total_duration:.2f}s")

        return ModelResult(
            model=model,
            prompt=prompt,
            response=response_text,
            performance=performance
        )

    async def _monitor_system(self, stop_event: asyncio.Event, metrics: Dict[str, Any]):
        """
        Monitor system resource usage during benchmark execution.

        Args:
            stop_event: Event to signal when to stop monitoring
            metrics: Shared dictionary to store metrics
        """
        while not stop_event.is_set():
            # Get current metrics
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory_percent = psutil.virtual_memory().percent

            # Record peak values
            metrics["peak_memory"] = max(metrics["peak_memory"], memory_percent)
            metrics["peak_cpu"] = max(metrics["peak_cpu"], cpu_percent)

            # Record sample
            metrics["samples"].append({
                "timestamp": time.time(),
                "cpu_percent": cpu_percent,
                "memory_percent": memory_percent
            })

            # Short sleep to reduce overhead
            await asyncio.sleep(0.2)


class StreamingBenchmarkStrategy(BenchmarkStrategy):
    """
    Streaming benchmark strategy that analyzes token-by-token generation.

    This strategy collects detailed metrics about each token's generation time,
    allowing for analysis of generation patterns and bottlenecks.
    """

    @log_execution_time
    async def _benchmark_model(self, client: OllamaClient, model: str, prompt: str, **kwargs) -> ModelResult:
        """
        Benchmark a model with token-by-token analysis.

        Args:
            client: OllamaClient instance
            model: Name of the model to benchmark
            prompt: Prompt to send to the model
            **kwargs: Additional parameters for the benchmark

        Returns:
            ModelResult with token-level performance metrics
        """
        self.logger.info(f"Running streaming benchmark for model: {model}")

        start_time = time.time()
        response_text = ""
        token_count = 0
        token_metrics = []
        last_token_time = start_time

        # Generate the response and measure each token
        async for chunk in client.generate(model, prompt, stream=True, request_id=self.request_id, **kwargs):
            current_time = time.time()

            if "response" in chunk:
                new_text = chunk["response"]
                response_text += new_text

                # Record token metrics
                token_metrics.append({
                    "token": new_text,
                    "time": current_time - last_token_time,
                    "cumulative_time": current_time - start_time
                })

                last_token_time = current_time

            if "eval_count" in chunk:
                token_count = chunk["eval_count"]

        # Calculate performance metrics
        end_time = time.time()
        total_duration = end_time - start_time
        tokens_per_second = token_count / total_duration if total_duration > 0 else 0

        # Analyze token timing patterns
        token_times = [metric["time"] for metric in token_metrics]

        performance = {
            "total_duration": total_duration,
            "token_count": token_count,
            "tokens_per_second": tokens_per_second,
            "token_metrics": token_metrics,
            "max_token_time": max(token_times) if token_times else 0,
            "min_token_time": min(token_times) if token_times else 0,
            "avg_token_time": sum(token_times) / len(token_times) if token_times else 0
        }

        self.logger.info(f"Streaming benchmark completed for {model}: {token_count} tokens in {total_duration:.2f}s")

        return ModelResult(
            model=model,
            prompt=prompt,
            response=response_text,
            performance=performance
        )


# [ANCHOR:c5e8d9f0-3c2a-4a1b-94ac-782f4b7e9d1]
# Reason: Factory pattern implementation for benchmark strategies
class BenchmarkStrategyFactory:
    """
    Factory for creating benchmark strategy instances.

    This factory allows the application to select different benchmark strategies
    based on the requirements for a particular benchmark run.
    """

    # Registry of available strategies
    _strategies: Dict[str, Type[BenchmarkStrategy]] = {}

    @classmethod
    def register(cls, strategy_type: str, strategy_class: Type[BenchmarkStrategy]):
        """
        Register a strategy class with the factory.

        Args:
            strategy_type: Unique identifier for the strategy
            strategy_class: Class implementing the BenchmarkStrategy interface
        """
        cls._strategies[strategy_type] = strategy_class

    @classmethod
    def create(cls, strategy_type: str) -> BenchmarkStrategy:
        """
        Create a strategy instance based on the strategy type.

        Args:
            strategy_type: Identifier for the strategy to create

        Returns:
            Instance of the requested benchmark strategy

        Raises:
            ValueError: If the requested strategy type is not registered
        """
        if strategy_type not in cls._strategies:
            raise ValueError(f"Unknown strategy type: {strategy_type}")

        # Create and return a new instance of the strategy
        return cls._strategies[strategy_type]()


# Register the default strategies
BenchmarkStrategyFactory.register("basic", BasicBenchmarkStrategy)
BenchmarkStrategyFactory.register("detailed", DetailedBenchmarkStrategy)
BenchmarkStrategyFactory.register("streaming", StreamingBenchmarkStrategy)