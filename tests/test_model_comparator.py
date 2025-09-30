"""
Tests for the Model Comparator component.

This test suite verifies the functionality of the Model Comparator component,
which provides structured comparison between multiple LLM models using the same prompt.
"""

import unittest
import json
from unittest.mock import patch, MagicMock, AsyncMock
import sys
import os
import asyncio

# Add the project root to the path to ensure imports work correctly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The component we're testing
from model_comparator.core import ModelComparator


class TestModelComparator(unittest.TestCase):
    """Test suite for the ModelComparator class."""

    def setUp(self):
        """Set up test fixtures."""
        # Mock configuration for testing
        self.test_config = {
            "models": ["llama3.2", "wizardlm2"],
            "prompt_template": "Explain the concept of {topic} in simple terms.",
            "metrics": ["response_time", "token_count", "memory_usage"]
        }

        # Create the comparator instance with test configuration
        self.comparator = ModelComparator(self.test_config)

    @patch('model_comparator.core.OllamaClient')
    def test_compare_models_basic_functionality(self, mock_ollama_client):
        """Test that the comparator can run a basic comparison between models."""
        # Arrange
        # Mock the OllamaClient
        mock_client_instance = MagicMock()
        mock_ollama_client.return_value = mock_client_instance

        # Create mock async generator for chat responses
        async def mock_chat_generator(model, *args, **kwargs):
            responses = {
                "llama3.2": "Artificial Intelligence is like teaching computers to think and learn.",
                "wizardlm2": "AI is a field where we create smart computer programs."
            }
            yield {"message": {"content": responses[model]}}

        # Assign the mock chat method to the client
        mock_client_instance.chat = MagicMock(side_effect=mock_chat_generator)

        # Mock the _generate_with_metrics method for testing
        async def mock_generate_with_metrics(model, prompt):
            metrics = {
                "llama3.2": {
                    "response_time": 1.5,
                    "time_to_first_token": 0.5,
                    "token_count": 12,
                    "memory_usage": 0.25
                },
                "wizardlm2": {
                    "response_time": 1.2,
                    "time_to_first_token": 0.4,
                    "token_count": 10,
                    "memory_usage": 0.3
                }
            }

            responses = {
                "llama3.2": "Artificial Intelligence is like teaching computers to think and learn.",
                "wizardlm2": "AI is a field where we create smart computer programs."
            }

            return {
                "response": responses[model],
                "metrics": metrics[model]
            }

        # Replace the real method with our mock
        self.comparator._generate_with_metrics = mock_generate_with_metrics

        # Act
        result = self.comparator.compare_models("Artificial Intelligence")

        # Assert
        # Verify basic structure of the result
        self.assertIsInstance(result, dict)
        self.assertIn("comparison_id", result)
        self.assertIn("timestamp", result)
        self.assertIn("prompt", result)
        self.assertIn("results", result)

        # Verify we got results for both models
        self.assertEqual(len(result["results"]), 2)
        self.assertIn("llama3.2", result["results"])
        self.assertIn("wizardlm2", result["results"])

        # Verify metrics are included
        for model in self.test_config["models"]:
            self.assertIn("metrics", result["results"][model])
            self.assertIn("response", result["results"][model])

            # Check each expected metric is present
            expected_metrics = ["response_time", "token_count", "memory_usage"]
            for metric in expected_metrics:
                self.assertIn(metric, result["results"][model]["metrics"])


if __name__ == "__main__":
    unittest.main()