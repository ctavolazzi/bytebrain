#!/usr/bin/env python3
"""
Script to demonstrate the benchmark caching functionality.

This script sends benchmark requests to the API and shows how subsequent
identical requests are served from the cache.
"""

import requests
import json
import time
from datetime import datetime
import sys
import os

# API endpoint
API_URL = "http://localhost:8000/api/benchmark/run"
STATS_URL = "http://localhost:8000/api/benchmark/cache/stats"
CLEAR_URL = "http://localhost:8000/api/benchmark/cache/clear"

# Test data
TEST_BENCHMARK = {
    "prompt": "Explain how quantum computing works in simple terms",
    "models": ["llama3.1", "mistral"],
    "benchmark_type": "basic",
    "options": {
        "temperature": 0.7,
        "max_tokens": 100
    }
}

def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 80)
    print(f" {text} ".center(80, "="))
    print("=" * 80 + "\n")

def format_time(seconds):
    """Format time in a human-readable format."""
    if seconds < 1:
        return f"{seconds*1000:.0f} ms"
    return f"{seconds:.2f} s"

def run_benchmark(skip_cache=False):
    """Run a benchmark and return the result and time taken."""
    url = API_URL
    if skip_cache:
        url += "?skip_cache=true"

    print(f"Sending request to {url}")
    start_time = time.time()
    response = requests.post(url, json=TEST_BENCHMARK)
    end_time = time.time()

    if response.status_code != 200:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None, 0

    return response.json(), end_time - start_time

def get_cache_stats():
    """Get cache statistics."""
    response = requests.get(STATS_URL)
    if response.status_code != 200:
        print(f"Error getting cache stats: {response.status_code}")
        return None

    return response.json()

def clear_cache():
    """Clear the cache."""
    response = requests.post(CLEAR_URL)
    if response.status_code != 200:
        print(f"Error clearing cache: {response.status_code}")
        return False

    return True

def main():
    """Run the demonstration."""
    print_header("Benchmark Caching Demonstration")

    # Clear the cache to start fresh
    print("Clearing cache...")
    if not clear_cache():
        print("Failed to clear cache. Exiting.")
        return
    print("Cache cleared successfully.")

    # Get initial cache stats
    print("\nInitial cache statistics:")
    stats = get_cache_stats()
    if stats:
        print(json.dumps(stats, indent=2))

    # Run benchmark with cache disabled (force new benchmark)
    print_header("First Run (Cache Disabled)")
    result1, time1 = run_benchmark(skip_cache=True)
    if not result1:
        print("Failed to run benchmark. Exiting.")
        return

    print(f"\nBenchmark completed in {format_time(time1)}")
    print(f"Benchmark ID: {result1['id']}")
    print(f"Number of results: {len(result1['results'])}")

    # Show first few characters of each response
    for i, result in enumerate(result1['results']):
        model = result['model']
        response_preview = result['response'][:50] + "..." if len(result['response']) > 50 else result['response']
        print(f"\nModel {i+1}: {model}")
        print(f"Response: {response_preview}")
        print(f"Performance: {json.dumps(result['performance'])}")

    # Get cache stats after first run
    print("\nCache statistics after first run:")
    stats = get_cache_stats()
    if stats:
        print(json.dumps(stats, indent=2))

    # Run benchmark again (should use cache)
    print_header("Second Run (Should Use Cache)")
    result2, time2 = run_benchmark()
    if not result2:
        print("Failed to run benchmark. Exiting.")
        return

    print(f"\nBenchmark completed in {format_time(time2)}")
    print(f"Benchmark ID: {result2['id']}")

    # Compare times
    time_diff = time1 - time2
    time_percent = (time_diff / time1) * 100 if time1 > 0 else 0
    print(f"\nTime comparison:")
    print(f"  First run (no cache): {format_time(time1)}")
    print(f"  Second run (cached): {format_time(time2)}")
    print(f"  Time saved: {format_time(time_diff)} ({time_percent:.1f}%)")

    # Get cache stats after second run
    print("\nCache statistics after second run:")
    stats = get_cache_stats()
    if stats:
        print(json.dumps(stats, indent=2))

    # Run with cache disabled to force new benchmark
    print_header("Third Run (Cache Disabled Again)")
    result3, time3 = run_benchmark(skip_cache=True)
    if not result3:
        print("Failed to run benchmark. Exiting.")
        return

    print(f"\nBenchmark completed in {format_time(time3)}")
    print(f"Benchmark ID: {result3['id']}")

    # Final cache stats
    print("\nFinal cache statistics:")
    stats = get_cache_stats()
    if stats:
        print(json.dumps(stats, indent=2))

    print_header("Demonstration Complete")
    print("Summary:")
    print(f"1. First run (no cache): {format_time(time1)}")
    print(f"2. Second run (cached): {format_time(time2)} - {time_percent:.1f}% faster")
    print(f"3. Third run (no cache): {format_time(time3)}")

    if result1['id'] == result2['id']:
        print("\nThe second run correctly used the cached result from the first run.")
    else:
        print("\nWarning: The second run did not use the cached result from the first run.")

    if result1['id'] != result3['id'] and result2['id'] != result3['id']:
        print("\nThe third run correctly generated a new result when cache was disabled.")
    else:
        print("\nWarning: The third run did not generate a new result when cache was disabled.")

if __name__ == "__main__":
    main()