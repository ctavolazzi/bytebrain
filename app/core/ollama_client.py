"""Async client for Ollama API with improved error handling and streaming support."""

import json
import time
import httpx
from typing import AsyncGenerator, Dict, List, Optional, Union, Any
import uuid

from app.core.patterns import Singleton
from app.core.logger import get_logger, log_execution_time, generate_request_id

# [ANCHOR:f4a6d3c2-b1e2-4f5a-8967-d3c4e5f6a7b8]
# Reason: Custom exception for Ollama API errors with detailed error information
class OllamaError(Exception):
    """Ollama API error."""
    def __init__(self, message: str, status_code: Optional[int] = None):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)

# [ANCHOR:e5d4c3b2-a1f2-3e4d-5c6b-7a8b9c0d1e2f]
# Reason: Singleton client for Ollama API to ensure efficient connection management
@Singleton
class OllamaClient:
    """
    Async client for Ollama API with improved error handling and streaming support.

    This client is implemented as a Singleton to ensure only one instance exists
    throughout the application, promoting efficient connection management and reuse.

    Attributes:
        host: Base URL for Ollama API
        logger: Configured logger instance for this client
    """

    def __init__(self, host: str = "http://localhost:11434"):
        """
        Initialize the client with the Ollama API host.

        Args:
            host: Base URL for Ollama API, defaults to localhost
        """
        self.host = host.rstrip("/")
        self.logger = get_logger("ollama_client")
        self.logger.info(f"Initializing OllamaClient with host: {self.host}")

        # Configure connection pool settings for better performance
        self.timeout = 60.0
        self.limits = httpx.Limits(max_keepalive_connections=5, max_connections=10)

        # Create a shared client for connection pooling
        self._client = httpx.AsyncClient(timeout=self.timeout, limits=self.limits)

    async def close(self):
        """Close the underlying HTTP client."""
        await self._client.aclose()
        self.logger.info("OllamaClient connections closed")

    @log_execution_time
    async def list_models(self, request_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get list of available models with metadata.

        Args:
            request_id: Optional request ID for tracing

        Returns:
            List of available models with metadata

        Raises:
            OllamaError: If the Ollama API request fails
        """
        url = f"{self.host}/api/tags"
        request_id = request_id or generate_request_id()
        logger = get_logger("ollama_client", request_id)

        logger.info(f"Fetching list of available models from {url}")
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(url, timeout=10.0)
                response.raise_for_status()
                result = response.json()
                models = result.get("models", [])
                logger.info(f"Successfully retrieved {len(models)} models")
                return models
        except httpx.HTTPStatusError as e:
            error_msg = f"Ollama API HTTP error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg, e.response.status_code)
        except httpx.RequestError as e:
            error_msg = f"Ollama API request error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg)

    @log_execution_time
    async def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        stream: bool = True,
        options: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Send a chat request to Ollama API with improved streaming support.

        Args:
            model: Name of the model to use
            messages: List of message objects with role and content
            stream: Whether to stream the response
            options: Additional options to pass to the API
            request_id: Optional request ID for tracing

        Yields:
            Response chunks from the API

        Raises:
            OllamaError: If the Ollama API request fails
        """
        url = f"{self.host}/api/chat"
        request_id = request_id or generate_request_id()
        logger = get_logger("ollama_client", request_id)

        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }

        if options:
            payload["options"] = options

        logger.info(f"Sending chat request to {model} with {len(messages)} messages")
        try:
            async with httpx.AsyncClient() as client:
                async with client.stream("POST", url, json=payload, timeout=self.timeout) as response:
                    response.raise_for_status()

                    logger.info(f"Chat request to {model} successful, processing response")
                    if stream:
                        # Handle streaming response
                        buffer = b""
                        chunk_count = 0
                        async for chunk in response.aiter_bytes():
                            buffer += chunk
                            if b"\n" in buffer:
                                lines = buffer.split(b"\n")
                                buffer = lines.pop()  # Keep the last potentially incomplete line

                                for line in lines:
                                    if line:  # Skip empty lines
                                        try:
                                            chunk_count += 1
                                            yield json.loads(line)
                                        except json.JSONDecodeError as e:
                                            error_msg = f"Failed to parse response: {e}"
                                            logger.error(error_msg)
                                            raise OllamaError(error_msg)

                        # Process any remaining data in buffer
                        if buffer:
                            try:
                                chunk_count += 1
                                yield json.loads(buffer)
                            except json.JSONDecodeError as e:
                                error_msg = f"Failed to parse response: {e}"
                                logger.error(error_msg)
                                raise OllamaError(error_msg)

                        logger.info(f"Completed streaming response with {chunk_count} chunks")
                    else:
                        # Handle non-streaming response
                        result = await response.json()
                        logger.info(f"Received complete response from {model}")
                        yield result

        except httpx.HTTPStatusError as e:
            error_msg = f"Ollama API HTTP error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg, e.response.status_code)
        except httpx.RequestError as e:
            error_msg = f"Ollama API request error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg)

    @log_execution_time
    async def generate(
        self,
        model: str,
        prompt: str,
        stream: bool = True,
        options: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Send a completion request to Ollama API.

        Args:
            model: Name of the model to use
            prompt: Text prompt to send to the model
            stream: Whether to stream the response
            options: Additional options to pass to the API
            request_id: Optional request ID for tracing

        Yields:
            Response chunks from the API

        Raises:
            OllamaError: If the Ollama API request fails
        """
        url = f"{self.host}/api/generate"
        request_id = request_id or generate_request_id()
        logger = get_logger("ollama_client", request_id)

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
        }

        if options:
            payload["options"] = options

        # Log prompt but truncate if too long
        log_prompt = prompt if len(prompt) < 100 else f"{prompt[:97]}..."
        logger.info(f"Generating completion for model {model} with prompt: {log_prompt}")

        try:
            async with httpx.AsyncClient() as client:
                start_time = time.time()
                async with client.stream("POST", url, json=payload, timeout=self.timeout) as response:
                    response.raise_for_status()

                    logger.info(f"Generate request to {model} successful, processing response")
                    if stream:
                        # Handle streaming response
                        buffer = b""
                        chunk_count = 0
                        token_count = 0

                        async for chunk in response.aiter_bytes():
                            buffer += chunk
                            if b"\n" in buffer:
                                lines = buffer.split(b"\n")
                                buffer = lines.pop()  # Keep the last potentially incomplete line

                                for line in lines:
                                    if line:  # Skip empty lines
                                        try:
                                            chunk_count += 1
                                            parsed = json.loads(line)

                                            # Count tokens if available
                                            if "eval_count" in parsed:
                                                token_count = parsed["eval_count"]

                                            yield parsed
                                        except json.JSONDecodeError as e:
                                            error_msg = f"Failed to parse response: {e}"
                                            logger.error(error_msg)
                                            raise OllamaError(error_msg)

                        # Process any remaining data in buffer
                        if buffer:
                            try:
                                chunk_count += 1
                                parsed = json.loads(buffer)

                                # Final token count
                                if "eval_count" in parsed:
                                    token_count = parsed["eval_count"]

                                yield parsed
                            except json.JSONDecodeError as e:
                                error_msg = f"Failed to parse response: {e}"
                                logger.error(error_msg)
                                raise OllamaError(error_msg)

                        duration = time.time() - start_time
                        logger.info(f"Completed streaming response with {chunk_count} chunks, {token_count} tokens in {duration:.2f}s")
                    else:
                        # Handle non-streaming response
                        result = await response.json()
                        duration = time.time() - start_time
                        token_count = result.get("eval_count", 0)
                        logger.info(f"Received complete response from {model}: {token_count} tokens in {duration:.2f}s")
                        yield result

        except httpx.HTTPStatusError as e:
            error_msg = f"Ollama API HTTP error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg, e.response.status_code)
        except httpx.RequestError as e:
            error_msg = f"Ollama API request error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error: {e}"
            logger.error(error_msg, exc_info=True)
            raise OllamaError(error_msg)