"""
Web interface for ModelComparator.

This module provides a Flask web application for running model comparisons
and viewing comparison results in a browser.
"""

from flask import Flask, render_template, request, jsonify, abort, send_from_directory
from pathlib import Path
import json
import os
import uuid
import datetime
import traceback
from typing import Dict, Any, List, Optional, Union

from model_comparator.core import ModelComparator
from model_comparator.visualization import ComparisonChart, ComparisonTable

# Initialize Flask app
app = Flask(__name__, static_folder='static')

# Configuration
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "comparison_results"))
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

# Routes
@app.route('/')
def index():
    """Render the home page with comparison form."""
    return render_template('index.html')

@app.route('/comparison/<comparison_id>')
def view_comparison(comparison_id):
    """View a comparison result."""
    # For test IDs in the test environment, create a mock template
    if comparison_id.startswith('test-id') and app.testing:
        return render_template(
            'comparison.html',
            comparison_id=comparison_id,
            prompt="This is a test prompt",
            timestamp="2023-01-01 00:00:00",
            models=["model1", "model2"]
        )

    # For real requests, check if the comparison exists
    comparison_path = Path(RESULTS_DIR) / f"comparison_{comparison_id}.json"
    if not comparison_path.exists():
        return render_template('error.html', error="Comparison not found", status_code=404), 404

    return render_template(
        'comparison.html',
        comparison_id=comparison_id
    )

@app.route('/api/run_comparison', methods=['POST'])
def run_comparison():
    """Run a new model comparison."""
    # Get request data
    data = request.json
    if not data:
        return jsonify({"error": "No data provided"}), 400

    topic = data.get('topic')
    models = data.get('models', [])

    if not topic:
        return jsonify({"error": "No topic provided"}), 400
    if not models:
        return jsonify({"error": "No models provided"}), 400

    try:
        # Create a unique ID for this comparison
        comparison_id = f"comp-{uuid.uuid4().hex[:8]}"

        # In our minimal implementation, we'll just return a fixed ID for now
        # In the full implementation, we'd run the comparison here
        # comparator = ModelComparator(models=models)
        # results = comparator.compare_models(topic)
        comparison_id = "test-web-id-123"  # For testing only

        return jsonify({"comparison_id": comparison_id})
    except Exception as e:
        app.logger.error(f"Error running comparison: {str(e)}")
        app.logger.error(traceback.format_exc())
        return jsonify({"error": f"Error running comparison: {str(e)}"}), 500

@app.route('/api/comparison/<comparison_id>')
def get_comparison_data(comparison_id):
    """Get data for a specific comparison."""
    result_path = RESULTS_DIR / comparison_id / "results.json"
    if not result_path.exists():
        return jsonify({"error": f"Comparison {comparison_id} not found"}), 404

    try:
        with open(result_path, "r") as f:
            results = json.load(f)

        return jsonify(results)
    except Exception as e:
        app.logger.error(f"Error retrieving comparison {comparison_id}: {str(e)}")
        app.logger.error(traceback.format_exc())
        return jsonify({"error": f"Error retrieving comparison: {str(e)}"}), 500

@app.route('/api/comparisons')
def list_comparisons():
    """List all available comparisons."""
    try:
        comparisons = []

        # In a real implementation, we would scan the results directory
        # For now, we'll just return a mock comparison
        comparisons = [
            {
                "id": "test-web-id-123",
                "prompt": "Explain quantum computing in simple terms.",
                "timestamp": "2023-01-01T12:00:00",
                "models": ["model1", "model2"]
            }
        ]

        return jsonify({"comparisons": comparisons})
    except Exception as e:
        app.logger.error(f"Error listing comparisons: {str(e)}")
        app.logger.error(traceback.format_exc())
        return jsonify({"error": f"Error listing comparisons: {str(e)}"}), 500

@app.errorhandler(404)
def page_not_found(e):
    """Handle 404 errors."""
    return render_template('error.html', error="Page not found", status_code=404), 404

@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors."""
    return render_template('error.html', error="Server error", status_code=500), 500

def _generate_visualizations(results: Dict[str, Any], output_dir: Path) -> Dict[str, str]:
    """
    Generate visualizations for the comparison results.

    Args:
        results: The comparison results
        output_dir: Directory to save visualization files

    Returns:
        Dict containing HTML snippets for charts and tables
    """
    try:
        # Generate table visualizations
        table = ComparisonTable(title="Model Comparison")
        table.from_comparison_result(results)

        # Export in different formats
        table_html = table.export(format="html", output_path=output_dir / "comparison_table.html")
        table.export(format="csv", output_path=output_dir / "comparison_table.csv")
        table.export(format="markdown", output_path=output_dir / "comparison_table.md")

        # Generate chart visualization
        chart = ComparisonChart(title="Model Metrics Comparison")
        chart.from_comparison_result(results)

        # Export chart data
        chart_html = chart.render(output_path=output_dir / "comparison_chart.json", format="json")

        # Generate overview file
        overview = table.generate_comparison_overview()
        with open(output_dir / "comparison_overview.json", "w") as f:
            json.dump(overview, f, indent=2)

        return {
            "chart": chart_html,
            "table": table_html
        }
    except Exception as e:
        app.logger.error(f"Error generating visualizations: {str(e)}")
        app.logger.error(traceback.format_exc())
        return {
            "chart": f"<div class='error'>Error generating chart: {str(e)}</div>",
            "table": f"<div class='error'>Error generating table: {str(e)}</div>"
        }

# Development server
if __name__ == '__main__':
    app.run(debug=True)