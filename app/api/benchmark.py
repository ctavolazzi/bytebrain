"""Benchmark API endpoints."""

from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends, Query, Request
from fastapi.responses import JSONResponse
from typing import List, Dict, Any, Optional
import time

from app.core.ollama_client import OllamaClient, OllamaError
from app.core.benchmarking import get_benchmark_history, save_benchmark_results
from app.core.benchmarking_strategies import BenchmarkStrategyFactory
from app.core.cache_service import CacheService
from app.models.schemas import BenchmarkRequest, BenchmarkResponse, BenchmarkHistoryItem, CacheStats
from app.core.logger import get_logger, generate_request_id, log_execution_time

# [ANCHOR:3b4c5d6e-7f8a-9b0c-1d2e-3f4a5b6c7d8e]
# Reason: API router for benchmark endpoints with proper logging and error handling
router = APIRouter()

# Dependency to get an OllamaClient instance
def get_ollama_client() -> OllamaClient:
    """
    Get an OllamaClient instance.

    This dependency uses the Singleton pattern to ensure only one client
    instance is used throughout the application.

    Returns:
        OllamaClient: Configured OllamaClient instance
    """
    return OllamaClient()

# Dependency to get a CacheService instance
def get_cache_service() -> CacheService:
    """
    Get a CacheService instance.

    This dependency uses the Singleton pattern to ensure only one service
    instance is used throughout the application.

    Returns:
        CacheService: Configured CacheService instance
    """
    return CacheService.get_instance()

@router.post("/run", response_model=BenchmarkResponse)
@log_execution_time
async def run_benchmark(
    request: BenchmarkRequest,
    client: OllamaClient = Depends(get_ollama_client),
    cache_service: CacheService = Depends(get_cache_service),
    http_request: Request = None,
    skip_cache: bool = Query(False, description="Skip cache and force new benchmark")
):
    """
    Run benchmark with the given prompt and models.

    Args:
        request: The benchmark request containing prompt, models, and benchmark type
        client: OllamaClient instance for API communication
        cache_service: CacheService instance for caching results
        http_request: The FastAPI request object
        skip_cache: Whether to skip the cache and force a new benchmark

    Returns:
        BenchmarkResponse: The benchmark results

    Raises:
        HTTPException: If the request is invalid or the benchmark fails
    """
    # Generate a unique request ID for tracking
    request_id = generate_request_id()
    logger = get_logger("benchmark_api", request_id)

    # Validate request
    if not request.prompt:
        logger.error("Empty prompt provided in benchmark request")
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    if not request.models or len(request.models) == 0:
        logger.error("No models provided in benchmark request")
        raise HTTPException(status_code=400, detail="At least one model must be specified")

    logger.info(f"Benchmark requested for models: {request.models} with strategy: {request.benchmark_type}")

    try:
        # Check if result is in cache
        if not skip_cache:
            cached_result = cache_service.get_cached_result(
                request.prompt,
                request.models,
                request.benchmark_type,
                request.options
            )

            if cached_result:
                logger.info(f"Returning cached benchmark result")
                return cached_result

        # Get the appropriate benchmark strategy
        try:
            strategy = BenchmarkStrategyFactory.create(request.benchmark_type)
        except ValueError as e:
            logger.warning(f"Unknown benchmark type: {request.benchmark_type}, falling back to 'basic'")
            strategy = BenchmarkStrategyFactory.create("basic")

        # Execute the benchmark
        start_time = time.time()
        benchmark_result = await strategy.execute(
            client,
            request.models,
            request.prompt,
            **request.options
        )

        # Calculate overall duration
        duration = time.time() - start_time
        logger.info(f"Benchmark completed in {duration:.2f}s")

        # Save benchmark results
        result_id = save_benchmark_results(benchmark_result, request.subfolder)
        logger.info(f"Benchmark results saved with ID: {result_id}")

        # Cache the result
        cache_service.cache_result(
            request.prompt,
            request.models,
            request.benchmark_type,
            request.options,
            benchmark_result
        )

        return benchmark_result

    except OllamaError as e:
        logger.error(f"Ollama API error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ollama API error: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@router.get("/history", response_model=List[BenchmarkHistoryItem])
@log_execution_time
def get_history(
    limit: int = Query(20, description="Maximum number of history items to return"),
    subfolder: str = Query("user_prompts", description="Subfolder to get history from"),
    request: Request = None
):
    """
    Get benchmark history.

    Args:
        limit: Maximum number of history items to return
        subfolder: Subfolder to get history from
        request: The FastAPI request object

    Returns:
        List[BenchmarkHistoryItem]: List of benchmark history items

    Raises:
        HTTPException: If retrieving history fails
    """
    request_id = generate_request_id()
    logger = get_logger("benchmark_api", request_id)

    client_host = request.client.host if request else "unknown"
    logger.info(f"History request from {client_host} for {limit} items from '{subfolder}'")

    try:
        history = get_benchmark_history(subfolder=subfolder, limit=limit)
        logger.info(f"Successfully retrieved {len(history)} history items")
        return history
    except Exception as e:
        error_msg = f"Error retrieving history: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise HTTPException(status_code=500, detail=error_msg)

@router.get("/detail/{benchmark_id}", response_model=BenchmarkHistoryItem)
@log_execution_time
def get_benchmark_detail(benchmark_id: str, request: Request = None):
    """
    Get detailed benchmark results by ID.

    Args:
        benchmark_id: The ID of the benchmark to retrieve
        request: The FastAPI request object

    Returns:
        BenchmarkHistoryItem: The benchmark details

    Raises:
        HTTPException: If the benchmark is not found or retrieval fails
    """
    request_id = generate_request_id()
    logger = get_logger("benchmark_api", request_id)

    client_host = request.client.host if request else "unknown"
    logger.info(f"Detail request from {client_host} for benchmark ID: {benchmark_id}")

    try:
        # Get all history
        history = get_benchmark_history(limit=100)

        # Find the benchmark with the matching ID
        for item in history:
            if item.get("id") == benchmark_id:
                logger.info(f"Successfully retrieved benchmark details for ID: {benchmark_id}")
                return item

        # If not found
        error_msg = f"Benchmark with ID {benchmark_id} not found"
        logger.warning(error_msg)
        raise HTTPException(status_code=404, detail=error_msg)
    except HTTPException:
        raise
    except Exception as e:
        error_msg = f"Error retrieving benchmark: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise HTTPException(status_code=500, detail=error_msg)

@router.get("/models")
@log_execution_time
async def get_available_models(
    client: OllamaClient = Depends(get_ollama_client),
    request: Request = None
):
    """
    Get a list of available Ollama models.

    Args:
        client: OllamaClient instance for API communication
        request: The FastAPI request object

    Returns:
        dict: Dictionary containing list of available models

    Raises:
        HTTPException: If listing models fails
    """
    request_id = generate_request_id()
    logger = get_logger("benchmark_api", request_id)

    client_host = request.client.host if request else "unknown"
    logger.info(f"Models list request from {client_host}")

    try:
        models = await client.list_models(request_id=request_id)
        model_names = [model.get("name") for model in models]
        logger.info(f"Successfully retrieved {len(model_names)} models")
        return {"models": model_names}
    except OllamaError as e:
        error_msg = f"Ollama API error: {e.message}"
        logger.error(error_msg, exc_info=True)
        raise HTTPException(
            status_code=e.status_code if e.status_code else 500,
            detail=error_msg
        )
    except Exception as e:
        error_msg = f"Error listing models: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise HTTPException(status_code=500, detail=error_msg)

@router.get("/cache/stats", response_model=CacheStats)
@log_execution_time
def get_cache_statistics(
    cache_service: CacheService = Depends(get_cache_service),
    request: Request = None
):
    """
    Get cache statistics.

    Args:
        cache_service: CacheService instance for retrieving stats
        request: The FastAPI request object

    Returns:
        CacheStats: Statistics for the cache

    Raises:
        HTTPException: If retrieving statistics fails
    """
    request_id = generate_request_id()
    logger = get_logger("benchmark_api", request_id)

    client_host = request.client.host if request else "unknown"
    logger.info(f"Cache stats request from {client_host}")

    try:
        stats = cache_service.get_cache_stats()
        logger.info(f"Successfully retrieved cache stats")
        return {"timestamp": time.time(), "stats": stats}
    except Exception as e:
        error_msg = f"Error retrieving cache stats: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise HTTPException(status_code=500, detail=error_msg)

@router.post("/cache/clear")
@log_execution_time
def clear_cache(
    cache_service: CacheService = Depends(get_cache_service),
    request: Request = None
):
    """
    Clear the benchmark cache.

    Args:
        cache_service: CacheService instance for clearing cache
        request: The FastAPI request object

    Returns:
        dict: Success message

    Raises:
        HTTPException: If clearing the cache fails
    """
    request_id = generate_request_id()
    logger = get_logger("benchmark_api", request_id)

    client_host = request.client.host if request else "unknown"
    logger.info(f"Cache clear request from {client_host}")

    try:
        cache_service.clear_cache()
        logger.info("Successfully cleared cache")
        return {"status": "success", "message": "Cache cleared successfully"}
    except Exception as e:
        error_msg = f"Error clearing cache: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise HTTPException(status_code=500, detail=error_msg)