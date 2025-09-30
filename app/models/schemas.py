from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any, Literal
from datetime import datetime

class SystemInfo(BaseModel):
    platform: str
    processor: str
    python_version: str
    cpu: Dict[str, Any]
    memory: Dict[str, Any]
    gpu: Optional[List[Dict[str, Any]]] = None

class PerformanceMetrics(BaseModel):
    """Performance metrics model."""
    total_duration: float
    token_count: Optional[int] = None
    tokens_per_second: Optional[float] = None
    cpu_percent: Optional[float] = None
    memory_usage: Optional[float] = None
    peak_memory_percent: Optional[float] = None
    max_token_time: Optional[float] = None
    min_token_time: Optional[float] = None
    avg_token_time: Optional[float] = None
    metrics_samples: Optional[List[Dict[str, Any]]] = None
    token_metrics: Optional[List[Dict[str, Any]]] = None

class ModelResult(BaseModel):
    """Result model for a single model benchmark."""
    model: str
    prompt: str
    response: str
    performance: Dict[str, Any]

class BenchmarkRequest(BaseModel):
    """Request model for benchmark execution."""
    prompt: str = Field(..., description="The prompt to benchmark", min_length=1)
    models: List[str] = Field(..., description="List of models to benchmark")
    benchmark_type: str = Field("basic", description="Type of benchmark to run: basic, detailed, or streaming")
    options: Dict[str, Any] = Field(default_factory=dict, description="Additional options for the benchmark")
    subfolder: str = Field("user_prompts", description="Subfolder to save benchmark results")

class BenchmarkResponse(BaseModel):
    """Response model for benchmark results."""
    id: str
    timestamp: str
    prompt: str
    results: List[ModelResult]
    system_info: Dict[str, Any]

class BenchmarkHistoryItem(BaseModel):
    """Model for benchmark history items."""
    id: str
    timestamp: str
    prompt: str
    results: List[Dict[str, Any]]
    system_info: Dict[str, Any]

class CacheStats(BaseModel):
    """Model for cache statistics."""
    timestamp: float = Field(..., description="Timestamp when stats were collected")
    stats: Dict[str, Any] = Field(..., description="Cache statistics")