"""Benchmarking utilities for Ollama models."""

import time
import psutil
import platform
import json
import os
import uuid
from datetime import datetime
import asyncio
from typing import List, Dict, Any, Optional

import GPUtil
from app.core.ollama_client import OllamaClient
from app.models.schemas import SystemInfo, PerformanceMetrics, ModelResult, BenchmarkResponse

def get_system_info() -> Dict[str, Any]:
    """Collect detailed system information."""
    cpu_info = {
        "physical_cores": psutil.cpu_count(logical=False),
        "total_cores": psutil.cpu_count(logical=True),
        "max_frequency": psutil.cpu_freq().max if psutil.cpu_freq() else None,
        "min_frequency": psutil.cpu_freq().min if psutil.cpu_freq() else None,
        "current_frequency": psutil.cpu_freq().current if psutil.cpu_freq() else None,
    }

    memory = psutil.virtual_memory()
    memory_info = {
        "total": memory.total / (1024 ** 3),  # GB
        "available": memory.available / (1024 ** 3),  # GB
        "used": memory.used / (1024 ** 3),  # GB
        "percent_used": memory.percent
    }

    # Get GPU information if available
    try:
        gpus = GPUtil.getGPUs()
        gpu_info = [{
            "name": gpu.name,
            "memory_total": gpu.memoryTotal,
            "memory_used": gpu.memoryUsed,
            "memory_free": gpu.memoryFree,
            "temperature": gpu.temperature,
            "load": gpu.load
        } for gpu in gpus]
    except Exception:
        gpu_info = None

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu": cpu_info,
        "memory": memory_info,
        "gpu": gpu_info
    }

def get_performance_metrics() -> Dict[str, Any]:
    """Get current system performance metrics."""
    return {
        "cpu_percent": psutil.cpu_percent(interval=0.5, percpu=True),
        "cpu_freq": psutil.cpu_freq().current if psutil.cpu_freq() else None,
        "memory_percent": psutil.virtual_memory().percent,
        "swap_percent": psutil.swap_memory().percent,
        "disk_usage": psutil.disk_usage('/').percent,
        "network": {
            "bytes_sent": psutil.net_io_counters().bytes_sent,
            "bytes_recv": psutil.net_io_counters().bytes_recv
        }
    }

async def monitor_system(stop_event: asyncio.Event, metrics: Dict[str, Any]):
    """Monitor system resources during benchmark."""
    max_memory = 0
    max_gpu_memory = 0

    while not stop_event.is_set():
        memory = psutil.virtual_memory()
        if memory.percent > max_memory:
            max_memory = memory.percent

        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                current_gpu_memory = max(gpu.memoryUsed for gpu in gpus)
                if current_gpu_memory > max_gpu_memory:
                    max_gpu_memory = current_gpu_memory
        except:
            pass

        await asyncio.sleep(0.5)

    metrics["max_memory_used"] = max_memory
    metrics["max_gpu_memory_used"] = max_gpu_memory

async def benchmark_model(client: OllamaClient, model_name: str, prompt: str) -> ModelResult:
    """Benchmark a single model with the given prompt."""
    print(f"Testing {model_name}...")

    # Initialize monitoring metrics
    monitoring_metrics = {}
    stop_monitoring = asyncio.Event()
    monitor_task = asyncio.create_task(
        monitor_system(stop_monitoring, monitoring_metrics)
    )

    try:
        # Initial system state
        start_metrics = get_performance_metrics()
        start_time = time.time()
        first_token_time = None
        response_text = ""
        token_count = 0

        # Get streaming response
        async for chunk in client.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            stream=True
        ):
            token = chunk.get("message", {}).get("content", "")
            response_text += token
            token_count += 1

            # Record first token time
            if token_count == 1:
                first_token_time = time.time() - start_time

        # Measure final metrics
        end_time = time.time()
        end_metrics = get_performance_metrics()
        total_time = end_time - start_time

        # Stop monitoring
        stop_monitoring.set()
        await monitor_task

        # Calculate tokens per second
        tokens_per_second = token_count / total_time if total_time > 0 else 0

        return ModelResult(
            model_name=model_name,
            total_time=total_time,
            first_token_time=first_token_time,
            tokens_per_second=tokens_per_second,
            total_tokens=token_count,
            response=response_text,
            start_metrics=PerformanceMetrics(**start_metrics),
            end_metrics=PerformanceMetrics(**end_metrics),
            max_memory_used=monitoring_metrics.get("max_memory_used"),
            max_gpu_memory_used=monitoring_metrics.get("max_gpu_memory_used")
        )

    except Exception as e:
        # Make sure to stop monitoring if there's an error
        stop_monitoring.set()
        await monitor_task
        raise e

async def run_benchmarks(client: OllamaClient, model_names: List[str], prompt: str) -> BenchmarkResponse:
    """Run benchmarks for multiple models with the given prompt."""
    system_info = get_system_info()
    results = []

    for model in model_names:
        try:
            result = await benchmark_model(client, model, prompt)
            results.append(result)
        except Exception as e:
            print(f"Error benchmarking {model}: {e}")
            # Add a failed result
            results.append(
                ModelResult(
                    model_name=model,
                    total_time=0,
                    first_token_time=None,
                    tokens_per_second=0,
                    total_tokens=0,
                    response=f"Error: {str(e)}",
                    start_metrics=PerformanceMetrics(**get_performance_metrics()),
                    end_metrics=PerformanceMetrics(**get_performance_metrics())
                )
            )

    # Create benchmark response
    benchmark_response = BenchmarkResponse(
        results=results,
        system_info=SystemInfo(**system_info),
        prompt=prompt
    )

    # Save the results
    save_benchmark_results(benchmark_response)

    return benchmark_response

def save_benchmark_results(benchmark: BenchmarkResponse, subfolder: str = "user_prompts") -> str:
    """Save benchmark results to a JSON file."""
    # Create a unique ID for this benchmark
    benchmark_id = str(uuid.uuid4())

    # Ensure directory exists
    results_dir = os.path.join("benchmark_results", subfolder)
    os.makedirs(results_dir, exist_ok=True)

    # Create filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{benchmark_id}.json"
    filepath = os.path.join(results_dir, filename)

    # Save to file
    with open(filepath, "w") as f:
        # Add ID to the data before saving
        data = benchmark.model_dump()
        data["id"] = benchmark_id
        json.dump(data, f, indent=2, default=str)

    return benchmark_id

def get_benchmark_history(subfolder: str = "user_prompts", limit: int = 20) -> List[Dict[str, Any]]:
    """Get benchmark history."""
    history = []
    history_dir = os.path.join("benchmark_results", subfolder)

    if os.path.exists(history_dir):
        for filename in sorted(os.listdir(history_dir), reverse=True):
            if filename.endswith('.json'):
                with open(os.path.join(history_dir, filename), 'r') as f:
                    try:
                        data = json.load(f)
                        # Make sure it has an ID
                        if "id" not in data:
                            data["id"] = filename.split("_")[-1].split(".")[0]
                        history.append(data)
                    except json.JSONDecodeError:
                        continue

            # Limit the number of history items
            if len(history) >= limit:
                break

    return history