"""
Tests for the Model Comparator visualization components.

This test suite verifies the functionality of the visualization components
that generate charts and tables from model comparison results.
"""

import unittest
import sys
import os
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add the project root to the path to ensure imports work correctly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the components to test
from model_comparator.visualization import ComparisonChart, ComparisonTable


class TestVisualizationComponents(unittest.TestCase):
    """Test suite for visualization components."""

    def setUp(self):
        """Set up test fixtures."""
        # Create a mock comparison result for testing
        self.mock_result = {
            "comparison_id": "test-comparison-123",
            "timestamp": "2025-03-04T12:30:00",
            "prompt": "Explain quantum computing in simple terms",
            "results": {
                "llama3.2": {
                    "response": "Quantum computing uses quantum bits or qubits which can be both 0 and 1 at the same time.",
                    "metrics": {
                        "response_time": 2.5,
                        "time_to_first_token": 0.8,
                        "token_count": 18,
                        "memory_usage": 0.45
                    }
                },
                "wizardlm2": {
                    "response": "Quantum computers use quantum mechanics to process information in new ways.",
                    "metrics": {
                        "response_time": 1.8,
                        "time_to_first_token": 0.6,
                        "token_count": 12,
                        "memory_usage": 0.52
                    }
                }
            }
        }

        # Create a temporary directory for test outputs
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        """Clean up after tests."""
        self.temp_dir.cleanup()

    def test_chart_creation_from_result(self):
        """Test creating a chart from comparison results."""
        # Create chart instance
        chart = ComparisonChart(title="Test Chart")

        # Load data from the mock result
        chart.from_comparison_result(self.mock_result)

        # Check that the data was loaded correctly
        self.assertEqual(chart.data["comparison_id"], "test-comparison-123")
        self.assertEqual(chart.data["prompt"], "Explain quantum computing in simple terms")
        self.assertIn("llama3.2", chart.data["metrics_by_model"])
        self.assertIn("wizardlm2", chart.data["metrics_by_model"])

        # Test chart rendering
        chart_data = json.loads(chart.render())

        # Verify structure of the rendered data
        self.assertEqual(chart_data["title"], "Test Chart")
        self.assertEqual(chart_data["chart_type"], "bar")
        self.assertEqual(len(chart_data["labels"]), 2)  # Two models
        self.assertIn("llama3.2", chart_data["labels"])
        self.assertIn("wizardlm2", chart_data["labels"])

        # Check that datasets were created for each metric
        metrics = ["response_time", "time_to_first_token", "token_count", "memory_usage"]
        dataset_labels = [dataset["label"] for dataset in chart_data["datasets"]]
        for metric in metrics:
            self.assertIn(metric, dataset_labels)

    def test_chart_file_output(self):
        """Test saving chart output to a file."""
        # Create chart and load data
        chart = ComparisonChart()
        chart.from_comparison_result(self.mock_result)

        # Define output path
        output_path = Path(self.temp_dir.name) / "test_chart.json"

        # Render to file
        result_path = chart.render(output_path=output_path, format="json")

        # Check that the file was created
        self.assertTrue(output_path.exists())
        self.assertEqual(str(output_path), result_path)

        # Verify file contents
        with open(output_path, "r") as f:
            data = json.load(f)
            self.assertEqual(data["chart_type"], "bar")
            self.assertIn("datasets", data)

    def test_table_creation_from_result(self):
        """Test creating a table from comparison results."""
        # Create table instance
        table = ComparisonTable(title="Test Table")

        # Load data from the mock result
        table.from_comparison_result(self.mock_result)

        # Generate a metrics table
        metrics_table = table.generate_metrics_table()

        # Check that the table has correct rows
        self.assertEqual(len(metrics_table), 2)  # One row per model

        # Check that the rows have the expected columns
        first_row = metrics_table[0]
        self.assertIn("Model", first_row)
        self.assertIn("response_time", first_row)
        self.assertIn("token_count", first_row)

        # Check formatting of values
        self.assertTrue(first_row["response_time"].endswith("s"))  # Time should be formatted with units
        self.assertTrue(first_row["token_count"].endswith("tokens"))  # Token count should have units

    def test_table_export_formats(self):
        """Test exporting tables in different formats."""
        # Create table and load data
        table = ComparisonTable()
        table.from_comparison_result(self.mock_result)

        # Test JSON export
        json_output = table.export(format="json")
        json_data = json.loads(json_output)
        self.assertEqual(len(json_data), 2)  # Two models

        # Test CSV export
        csv_output = table.export(format="csv")
        self.assertIn("Model,", csv_output)  # CSV header
        self.assertIn("response_time", csv_output)

        # Test Markdown export
        md_output = table.export(format="markdown")
        self.assertIn("| Model |", md_output)  # Markdown table syntax
        self.assertIn("| --- |", md_output)  # Separator row

        # Test HTML export
        html_output = table.export(format="html")
        self.assertIn("<table>", html_output)
        self.assertIn("<th>Model</th>", html_output)
        self.assertIn("</table>", html_output)

    def test_table_comparison_overview(self):
        """Test generating a comparison overview."""
        # Create table and load data
        table = ComparisonTable()
        table.from_comparison_result(self.mock_result)

        # Generate overview
        overview = table.generate_comparison_overview()

        # Check structure
        self.assertIn("models", overview)
        self.assertIn("responses", overview)
        self.assertIn("metrics_winners", overview)

        # Check winners calculation
        winners = overview["metrics_winners"]
        self.assertEqual(winners["response_time"]["model"], "wizardlm2")  # Lower is better
        self.assertEqual(winners["token_count"]["model"], "llama3.2")  # Higher is better


if __name__ == "__main__":
    unittest.main()