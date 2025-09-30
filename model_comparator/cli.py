"""
Command-Line Interface for the Model Comparator.

This module provides a CLI for running model comparisons
and viewing the results.
"""

import os
import sys
import json
import argparse
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path

from .core import ModelComparator
from .visualization import ComparisonChart, ComparisonTable


class ModelComparatorCLI:
    """Command-line interface for the Model Comparator component."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the CLI with configuration.

        Args:
            config: Dictionary containing configuration parameters:
                - models: List of model names to compare
                - prompt_template: Template string for prompts
                - metrics: List of metrics to track
                - output_dir: Directory to save results
        """
        self.config = config
        self.comparator = ModelComparator(config)

        # Ensure output directory exists
        self.output_dir = config.get("output_dir", "comparison_results")
        os.makedirs(self.output_dir, exist_ok=True)

    def run_comparison(self, topic: str) -> Dict[str, Any]:
        """
        Run a comparison with the given topic and display results.

        Args:
            topic: The topic to use in the prompt template

        Returns:
            The comparison results dictionary
        """
        print(f"\nRunning comparison for topic: {topic}")
        print(f"Models: {', '.join(self.config.get('models', []))}")
        print("-" * 50)

        # Run the comparison
        results = self.comparator.compare_models(topic)

        # Save results to file
        filename = f"comparison_{results['comparison_id']}.json"
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)

        # Display results
        self._display_results(results)

        # Generate visualization files
        viz_dir = Path(self.output_dir) / "visualizations" / results["comparison_id"]
        viz_dir.mkdir(parents=True, exist_ok=True)

        self._generate_visualizations(results, viz_dir)

        print(f"\nResults saved to: {filepath}")
        print(f"Visualizations saved to: {viz_dir}")

        return results

    def _display_results(self, results: Dict[str, Any]) -> None:
        """
        Display comparison results in a readable format.

        Args:
            results: The comparison results to display
        """
        print("\nModel Comparison Results")
        print("=" * 50)
        print(f"Prompt: {results['prompt']}")
        print(f"Timestamp: {results['timestamp']}")
        print(f"Comparison ID: {results['comparison_id']}")
        print("-" * 50)

        # Use the ComparisonTable to generate a markdown table
        table = ComparisonTable(title="Model Comparison")
        table.from_comparison_result(results)

        # Display the table in markdown format
        print("\n" + table.export(format="markdown"))

        # Generate and display the overview
        overview = table.generate_comparison_overview()
        print("\nMetrics Winners:")
        for metric, winner in overview["metrics_winners"].items():
            print(f"  - {metric}: {winner['model']} ({winner['value']})")

        # Display results for each model
        for model_name, model_data in results["results"].items():
            print(f"\nModel: {model_name}")
            print(f"Response: {model_data['response']}")

    def _generate_visualizations(self, results: Dict[str, Any], output_dir: Path) -> None:
        """
        Generate visualization files for the comparison results.

        Args:
            results: The comparison results
            output_dir: Directory to save visualization files
        """
        # Generate table visualizations
        table = ComparisonTable(title="Model Comparison")
        table.from_comparison_result(results)

        # Export in different formats
        table.export(format="html", output_path=output_dir / "comparison_table.html")
        table.export(format="csv", output_path=output_dir / "comparison_table.csv")
        table.export(format="markdown", output_path=output_dir / "comparison_table.md")

        # Generate chart visualization
        chart = ComparisonChart(title="Model Metrics Comparison")
        chart.from_comparison_result(results)

        # Export chart data
        chart.render(output_path=output_dir / "comparison_chart.json", format="json")

        # Generate overview file
        overview = table.generate_comparison_overview()
        with open(output_dir / "comparison_overview.json", "w") as f:
            json.dump(overview, f, indent=2)

    def parse_and_run(self) -> Dict[str, Any]:
        """
        Parse command-line arguments and run a comparison.

        Returns:
            The comparison results dictionary
        """
        parser = argparse.ArgumentParser(description="Compare multiple LLM models with the same prompt")
        parser.add_argument("--topic", required=True, help="The topic to use in the prompt")
        parser.add_argument("--models", help="Comma-separated list of models to compare")
        parser.add_argument("--output-dir", help="Directory to save results")
        parser.add_argument("--viz-format", default="all",
                          help="Visualization formats to generate (all, html, csv, markdown, json)")

        args = parser.parse_args()

        # Update config with command-line arguments
        if args.models:
            self.config["models"] = args.models.split(",")

        if args.output_dir:
            self.output_dir = args.output_dir
            os.makedirs(self.output_dir, exist_ok=True)

        # Store viz format preference
        self.config["viz_format"] = args.viz_format

        # Run the comparison
        return self.run_comparison(args.topic)


def main():
    """Main entry point for the CLI."""
    # Default configuration
    config = {
        "models": ["llama3.2", "wizardlm2"],
        "prompt_template": "Explain the concept of {topic} in simple terms.",
        "metrics": ["response_time", "token_count", "memory_usage"],
        "output_dir": "comparison_results"
    }

    # Create CLI and run
    cli = ModelComparatorCLI(config)
    cli.parse_and_run()


if __name__ == "__main__":
    main()