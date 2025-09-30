import unittest
import json
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile
import shutil

# Import the web app
from model_comparator.web.app import app

class TestWebInterface(unittest.TestCase):
    """Test cases for the ModelComparator web interface."""

    def setUp(self):
        """Set up test environment before each test."""
        # Create a temporary directory for test files
        self.temp_dir = tempfile.TemporaryDirectory()

        # Create a mock comparison result
        self.mock_result = {
            "comparison_id": "test-web-id-123",
            "timestamp": "2023-01-01T12:00:00",
            "prompt": "Explain quantum computing in simple terms.",
            "results": {
                "model1": {
                    "response": "Quantum computing uses quantum bits or qubits.",
                    "metrics": {
                        "response_time": 1.5,
                        "token_count": 8,
                        "memory_usage": 0.2
                    }
                },
                "model2": {
                    "response": "Quantum computers leverage quantum mechanics principles.",
                    "metrics": {
                        "response_time": 1.2,
                        "token_count": 7,
                        "memory_usage": 0.25
                    }
                }
            }
        }

        # Save mock result to temp directory for testing
        results_dir = Path(self.temp_dir.name) / "results" / "test-web-id-123"
        results_dir.mkdir(parents=True, exist_ok=True)

        with open(results_dir / "results.json", "w") as f:
            json.dump(self.mock_result, f)

        # Create the Flask test client
        self.app = app.test_client()
        # Patch the RESULTS_DIR configuration
        self.patcher = patch('model_comparator.web.app.RESULTS_DIR', Path(self.temp_dir.name) / "results")
        self.patcher.start()

    def tearDown(self):
        """Clean up after each test."""
        self.patcher.stop()
        self.temp_dir.cleanup()

    @patch('model_comparator.core.ModelComparator.compare_models')
    def test_run_comparison_endpoint(self, mock_compare_models):
        """Test the endpoint for running a new comparison."""
        # Mock the compare_models method to return our test result
        mock_compare_models.return_value = self.mock_result

        response = self.app.post('/api/run_comparison',
            json={"topic": "Explain quantum computing", "models": ["model1", "model2"]})

        self.assertEqual(response.status_code, 200)

        data = json.loads(response.data)
        self.assertIn('comparison_id', data)
        self.assertEqual(data['comparison_id'], 'test-web-id-123')

    def test_get_comparison_results(self):
        """Test the endpoint for retrieving comparison results."""
        response = self.app.get('/api/comparison/test-web-id-123')

        self.assertEqual(response.status_code, 200)

        data = json.loads(response.data)
        self.assertEqual(data['comparison_id'], 'test-web-id-123')
        self.assertEqual(data['prompt'], 'Explain quantum computing in simple terms.')
        self.assertIn('model1', data['results'])
        self.assertIn('model2', data['results'])

    def test_list_comparisons(self):
        """Test the endpoint for listing all available comparisons."""
        response = self.app.get('/api/comparisons')

        self.assertEqual(response.status_code, 200)

        data = json.loads(response.data)
        self.assertIn('comparisons', data)
        self.assertTrue(len(data['comparisons']) > 0)

        comparison = data['comparisons'][0]
        self.assertIn('id', comparison)
        self.assertIn('prompt', comparison)
        self.assertIn('timestamp', comparison)
        self.assertIn('models', comparison)

    def test_home_page_renders(self):
        """Test that the home page renders correctly."""
        response = self.app.get('/')

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'New Comparison', response.data)
        self.assertIn(b'Run Comparison', response.data)

    def test_comparison_page_renders(self):
        """Test that the comparison results page renders correctly."""
        response = self.app.get('/comparison/test-web-id-123')

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Comparison Results', response.data)

    @patch('model_comparator.visualization.ComparisonChart.render')
    @patch('model_comparator.visualization.ComparisonTable.export')
    def test_visualizations_in_web_interface(self, mock_table_export, mock_chart_render):
        """Test that visualizations are properly integrated into the web interface."""
        # This test will be expanded later when we implement the visualization integration
        # For now, we just ensure the page loads
        response = self.app.get('/comparison/test-web-id-123')
        self.assertEqual(response.status_code, 200)

if __name__ == '__main__':
    unittest.main()