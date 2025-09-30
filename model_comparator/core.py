"""
Core implementation of the Model Comparator.

This module contains the main ModelComparator class that handles
comparing different LLM models using standardized metrics.
"""

import uuid
import time
import psutil
import asyncio
from datetime import datetime
from typing import Dict, List, Any, Optional

# Import the Ollama client
try:
    from ollama_client import OllamaClient
except ImportError:
    # For testing purposes, provide a mock class if not available
    class OllamaClient:
        def __init__(self):
            pass

        async def chat(self, model, messages, **kwargs):
            """Mock implementation."""
            yield {
                "message": {
                    "content": f"Response from {model}"
                }
            }


class ModelComparator:
    """
    A class for comparing responses and performance metrics between different LLM models.

    This class provides a structured way to run the same prompt through multiple
    models and compare their responses, performance, and resource usage.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the ModelComparator with configuration.

        Args:
            config: Dictionary containing configuration parameters:
                - models: List of model names to compare
                - prompt_template: Template string for prompts
                - metrics: List of metrics to track
        """
        self.config = config
        self.client = OllamaClient()

    async def _generate_with_metrics(self, model: str, prompt: str) -> Dict[str, Any]:
        """
        Generate a response from a model and collect metrics.

        Args:
            model: The model to use
            prompt: The prompt to send

        Returns:
            Dictionary containing response and metrics
        """
        # Start timing
        start_time = time.time()

        # Record initial resource usage
        process = psutil.Process()
        initial_memory = process.memory_info().rss / (1024 * 1024)  # Convert to MB

        # Prepare message format for the model
        messages = [{"role": "user", "content": prompt}]

        # Collect the full response
        response_text = ""
        time_to_first_token = None

        # Generate a response from the model
        async for chunk in self.client.chat(model, messages, stream=True):
            # Get the content from the chunk
            if isinstance(chunk, dict) and "message" in chunk:
                content = chunk["message"].get("content", "")
                if content:
                    # Record time to first token if this is the first content
                    if not response_text and not time_to_first_token:
                        time_to_first_token = time.time() - start_time
                    response_text += content

        # Calculate final metrics
        end_time = time.time()
        total_time = end_time - start_time
        final_memory = process.memory_info().rss / (1024 * 1024)  # Convert to MB
        memory_delta = final_memory - initial_memory

        # Estimate token count (simplified)
        estimated_tokens = len(response_text.split())

        # Collect metrics
        metrics = {
            "response_time": total_time,
            "time_to_first_token": time_to_first_token or 0,
            "token_count": estimated_tokens,
            "memory_usage": memory_delta if memory_delta > 0 else 0
        }

        return {
            "response": response_text,
            "metrics": metrics
        }

    def compare_models(self, topic: str) -> Dict[str, Any]:
        """
        Compare multiple models using the same prompt.

        Args:
            topic: The topic to use in the prompt template

        Returns:
            Dictionary containing comparison results and metrics
        """
        # Format the prompt using the template
        prompt_template = self.config.get("prompt_template", "{topic}")
        prompt = prompt_template.format(topic=topic)

        # Generate unique ID for this comparison
        comparison_id = str(uuid.uuid4())

        # Get current timestamp
        timestamp = datetime.now().isoformat()

        # Initialize results dictionary
        results = {}

        # Run each model and collect results
        for model in self.config.get("models", []):
            # Use asyncio to run the async method
            model_result = asyncio.run(self._generate_with_metrics(model, prompt))

            # Store results
            results[model] = model_result

        # Return structured comparison results
        return {
            "comparison_id": comparison_id,
            "timestamp": timestamp,
            "prompt": prompt,
            "results": results
        }