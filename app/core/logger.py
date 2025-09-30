"""
Standardized logging utility for the Ollama Benchmark application.

This module provides a structured logging system with consistent formatting,
multiple log levels, and context tracking for request traceability.
"""

import logging
import sys
import uuid
import time
from functools import wraps
from pathlib import Path
from typing import Callable, Optional, Any, Dict, Union

# Set up logging directory
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

# Configure logging format
LOG_FORMAT = "[%(asctime)s][%(module)s][%(levelname)s]%(request_id)s %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Configure file handlers
file_handler = logging.FileHandler(log_dir / "app.log")
file_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))

# Configure console handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))

# Create logger
logger = logging.getLogger("ollama_benchmark")
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# Add request_id to log records
class RequestIdFilter(logging.Filter):
    """Filter that adds request_id to log records."""

    def __init__(self, request_id: Optional[str] = None):
        """
        Initialize the filter with an optional request ID.

        Args:
            request_id: Optional request ID to use for all logs
        """
        super().__init__()
        self.request_id = request_id or ""

    def filter(self, record):
        """Add request_id attribute to the log record."""
        if not hasattr(record, 'request_id'):
            if self.request_id:
                record.request_id = f"[{self.request_id}]"
            else:
                record.request_id = ""
        return True

# Add the filter to the logger
logger.addFilter(RequestIdFilter())

# [ANCHOR:550e8400-e29b-41d4-a716-446655440000]
# Reason: Core logging functionality that ensures consistent logging across the application
def get_logger(module_name: str, request_id: Optional[str] = None) -> logging.Logger:
    """
    Get a configured logger for a specific module with optional request ID.

    Args:
        module_name: Name of the module requesting the logger
        request_id: Optional request ID for tracing

    Returns:
        logging.Logger: Configured logger instance

    Example:
        >>> logger = get_logger("benchmark_service", "req-123")
        >>> logger.info("Starting benchmark")
    """
    module_logger = logging.getLogger(f"ollama_benchmark.{module_name}")

    # Remove existing filters and add a new one with the request ID
    for f in module_logger.filters:
        if isinstance(f, RequestIdFilter):
            module_logger.removeFilter(f)

    module_logger.addFilter(RequestIdFilter(request_id))
    return module_logger

def generate_request_id() -> str:
    """
    Generate a unique request ID.

    Returns:
        str: Unique request ID
    """
    return str(uuid.uuid4())

def log_execution_time(func: Callable) -> Callable:
    """
    Decorator to log the execution time of a function.

    Args:
        func: The function to decorate

    Returns:
        Callable: The decorated function

    Example:
        >>> @log_execution_time
        >>> async def benchmark_model(model_name, prompt):
        >>>     # Function implementation
    """
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        func_logger = get_logger(func.__module__)
        start_time = time.time()
        func_logger.info(f"Starting {func.__name__} execution")

        try:
            result = await func(*args, **kwargs)
            execution_time = time.time() - start_time
            func_logger.info(f"Completed {func.__name__} in {execution_time:.4f} seconds")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            func_logger.error(f"Error in {func.__name__} after {execution_time:.4f} seconds: {str(e)}")
            raise

    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        func_logger = get_logger(func.__module__)
        start_time = time.time()
        func_logger.info(f"Starting {func.__name__} execution")

        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            func_logger.info(f"Completed {func.__name__} in {execution_time:.4f} seconds")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            func_logger.error(f"Error in {func.__name__} after {execution_time:.4f} seconds: {str(e)}")
            raise

    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return sync_wrapper

# Missing import for asyncio
import asyncio