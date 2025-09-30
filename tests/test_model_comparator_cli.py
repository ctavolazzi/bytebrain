"""
Tests for the Model Comparator CLI component.

This test suite verifies the functionality of the command-line interface
for the Model Comparator component.
"""

import unittest
import sys
import os
import io
import tempfile
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add the project root to the path to ensure imports work correctly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The components we're testing
from model_comparator.core import ModelComparator
from model_comparator.cli import ModelComparatorCLI
from model_comparator.visualization import ComparisonChart, ComparisonTable


class TestModelComparatorCLI(unittest.TestCase):
    """Test suite for the ModelComparatorCLI class."""

    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary directory for test outputs
        self.temp_dir = tempfile.TemporaryDirectory()

        # Basic configuration
        self.config = {
            "models": ["llama3.2", "wizardlm2"],
            "prompt_template": "Explain the concept of {topic} in simple terms.",
            "metrics": ["response_time", "token_count", "memory_usage"],
            "output_dir": self.temp_dir.name
        }

        # Create the CLI instance
        self.cli = ModelComparatorCLI(self.config)

    def tearDown(self):
        """Clean up after tests."""
        self.temp_dir.cleanup()

    @patch('model_comparator.core.ModelComparator.compare_models')
    @patch('model_comparator.visualization.ComparisonTable.export')
    @patch('model_comparator.visualization.ComparisonChart.render')
    def test_basic_cli_functionality(self, mock_chart_render, mock_table_export, mock_compare_models):
        """Test the basic functionality of the CLI."""
        # Arrange
        # Mock the compare_models method to return a predefined result
        mock_result = {
            "comparison_id": "test-id-123",
            "timestamp": "2023-01-01T12:00:00",
            "prompt": "Explain the concept of Artificial Intelligence in simple terms.",
            "results": {
                "llama3.2": {
                    "response": "AI is about teaching computers to learn.",
                    "metrics": {
                        "response_time": 1.5,
                        "token_count": 8,
                        "memory_usage": 0.25
                    }
                },
                "wizardlm2": {
                    "response": "Artificial Intelligence is smart software.",
                    "metrics": {
                        "response_time": 1.2,
                        "token_count": 5,
                        "memory_usage": 0.3
                    }
                }
            }
        }
        mock_compare_models.return_value = mock_result

        # Mock the visualization outputs
        mock_table_export.return_value = "| Model | response_time | token_count | memory_usage |\n| --- | --- | --- | --- |\n| llama3.2 | 1.50s | 8 tokens | 0.25 MB |\n| wizardlm2 | 1.20s | 5 tokens | 0.30 MB |"
        mock_chart_render.return_value = "chart_data.json"

        # Capture stdout
        captured_output = io.StringIO()
        sys.stdout = captured_output

        try:
            # Act
            self.cli.run_comparison("Artificial Intelligence")

            # Assert
            # Verify that the comparison was called with the correct argument
            mock_compare_models.assert_called_once_with("Artificial Intelligence")

            # Check that output contains key information
            output = captured_output.getvalue()
            self.assertIn("Model Comparison Results", output)
            self.assertIn("Artificial Intelligence", output)
            self.assertIn("llama3.2", output)
            self.assertIn("wizardlm2", output)

            # Check that a result file was created
            result_files = [f for f in os.listdir(self.temp_dir.name) if f.endswith('.json')]
            self.assertGreaterEqual(len(result_files), 1)

            # Check that the visualization directory was created
            viz_dir = Path(self.temp_dir.name) / "visualizations" / "test-id-123"
            self.assertTrue(viz_dir.exists(), f"Visualization directory {viz_dir} was not created")

            # Verify visualization methods were called
            self.assertGreaterEqual(mock_table_export.call_count, 1, "Table export was not called")
            self.assertGreaterEqual(mock_chart_render.call_count, 1, "Chart render was not called")

        finally:
            # Restore stdout
            sys.stdout = sys.__stdout__

    @patch('model_comparator.core.ModelComparator.compare_models')
    def test_cli_argument_parsing(self, mock_compare_models):
        """Test that the CLI properly parses command-line arguments."""
        # Mock the compare_models method
        mock_compare_models.return_value = {
            "comparison_id": "test-id-456",
            "timestamp": "2023-01-01T12:00:00",
            "prompt": "Explain the concept of Machine Learning in simple terms.",
            "results": {}  # Simplified for this test
        }

        # Mock sys.argv
        test_args = ["model_comparator_cli.py", "--topic", "Machine Learning",
                    "--models", "llama3.2,wizardlm2", "--viz-format", "html,json"]

        with patch('sys.argv', test_args):
            # Act
            self.cli.parse_and_run()

            # Assert
            mock_compare_models.assert_called_once_with("Machine Learning")
            # Check that the viz format was stored
            self.assertEqual(self.cli.config["viz_format"], "html,json")

    def test_visualization_file_generation(self):
        """Test that visualization files are actually generated."""
        # Create a real result to test with
        test_result = {
            "comparison_id": "test-viz-id",
            "timestamp": "2023-01-01T12:00:00",
            "prompt": "Explain visualization in simple terms.",
            "results": {
                "model1": {
                    "response": "Visualization means making data visual.",
                    "metrics": {
                        "response_time": 1.5,
                        "token_count": 6,
                        "memory_usage": 0.2
                    }
                },
                "model2": {
                    "response": "Visualization helps understand data better.",
                    "metrics": {
                        "response_time": 1.3,
                        "token_count": 5,
                        "memory_usage": 0.25
                    }
                }
            }
        }

        # Create the visualization directory
        viz_dir = Path(self.temp_dir.name) / "visualizations" / "test-viz-id"
        viz_dir.mkdir(parents=True, exist_ok=True)

        # Call the visualization method directly
        self.cli._generate_visualizations(test_result, viz_dir)

        # Check that the visualization files were created
        self.assertTrue((viz_dir / "comparison_table.html").exists())
        self.assertTrue((viz_dir / "comparison_table.csv").exists())
        self.assertTrue((viz_dir / "comparison_table.md").exists())
        self.assertTrue((viz_dir / "comparison_chart.json").exists())
        self.assertTrue((viz_dir / "comparison_overview.json").exists())

        # Check the content of one of the files
        with open(viz_dir / "comparison_overview.json", "r") as f:
            overview = json.load(f)
            self.assertEqual(overview["prompt"], "Explain visualization in simple terms.")
            self.assertIn("metrics_winners", overview)


if __name__ == "__main__":
    unittest.main()