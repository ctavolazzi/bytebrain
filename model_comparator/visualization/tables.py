"""
Table generation for model comparisons.

This module provides classes for creating tabular representations of
model comparison results.
"""

from typing import Dict, List, Any, Optional, Union, Callable
import json
from pathlib import Path
import csv
import datetime


class ComparisonTable:
    """
    Creates tabular representations of model comparison results.

    This class generates structured tables to display model comparison
    metrics and responses in a formatted, sortable manner.
    """

    def __init__(self,
                 title: str = "Model Comparison Table",
                 description: Optional[str] = None):
        """
        Initialize a new table generator.

        Args:
            title: Table title
            description: Optional table description
        """
        self.title = title
        self.description = description
        self.data: Dict[str, Any] = {}
        self.formatters: Dict[str, Callable] = {
            # Default formatters for common metrics
            "response_time": lambda x: f"{x:.2f}s",
            "time_to_first_token": lambda x: f"{x:.2f}s",
            "token_count": lambda x: f"{int(x)} tokens",
            "memory_usage": lambda x: f"{x:.2f} MB"
        }

    def from_comparison_result(self, result: Dict[str, Any]) -> "ComparisonTable":
        """
        Load data from a comparison result.

        Args:
            result: Dictionary containing comparison results

        Returns:
            Self for method chaining
        """
        if "results" not in result:
            raise ValueError("Invalid comparison result format: missing 'results' key")

        self.data = {
            "comparison_id": result.get("comparison_id", "unknown"),
            "timestamp": result.get("timestamp", datetime.datetime.now().isoformat()),
            "prompt": result.get("prompt", ""),
            "results": result["results"]
        }

        return self

    def add_formatter(self, metric_name: str, formatter: Callable) -> "ComparisonTable":
        """
        Add a custom formatter for a specific metric.

        Args:
            metric_name: Name of the metric to format
            formatter: Function that takes a value and returns a formatted string

        Returns:
            Self for method chaining
        """
        self.formatters[metric_name] = formatter
        return self

    def _format_value(self, metric: str, value: Any) -> str:
        """Format a value using the appropriate formatter."""
        if metric in self.formatters:
            try:
                return self.formatters[metric](value)
            except Exception:
                return str(value)
        return str(value)

    def generate_metrics_table(self,
                              metrics: Optional[List[str]] = None) -> List[Dict[str, str]]:
        """
        Generate a table of metrics for all models.

        Args:
            metrics: List of metrics to include (default: all metrics)

        Returns:
            List of dictionaries representing table rows
        """
        if not self.data:
            raise ValueError("No data to render. Load data first with from_comparison_result()")

        results = self.data.get("results", {})

        # If no metrics specified, find all unique metrics across all models
        if not metrics:
            metrics = set()
            for model_data in results.values():
                if "metrics" in model_data:
                    metrics.update(model_data["metrics"].keys())
            metrics = sorted(list(metrics))

        # Create the table
        table = []

        # Add a row for each model
        for model_name, model_data in results.items():
            row = {"Model": model_name}

            # Add each metric for this model
            model_metrics = model_data.get("metrics", {})
            for metric in metrics:
                value = model_metrics.get(metric, "N/A")
                row[metric] = self._format_value(metric, value)

            table.append(row)

        return table

    def generate_comparison_overview(self) -> Dict[str, Any]:
        """
        Generate an overview of the comparison.

        Returns:
            Dictionary with overview information
        """
        if not self.data:
            raise ValueError("No data to render. Load data first with from_comparison_result()")

        results = self.data.get("results", {})

        # Extract model names and responses
        models = list(results.keys())
        responses = {model: results[model].get("response", "") for model in models}

        # Calculate winner for each metric
        metrics_winners = {}
        for metric in self._get_all_metrics():
            # For most metrics, lower is better (time, memory)
            lower_better = metric not in ["token_count"]

            best_model = None
            best_value = None

            for model, data in results.items():
                if "metrics" not in data:
                    continue

                value = data["metrics"].get(metric)
                if value is None:
                    continue

                if best_value is None:
                    best_model = model
                    best_value = value
                elif (lower_better and value < best_value) or (not lower_better and value > best_value):
                    best_model = model
                    best_value = value

            if best_model:
                metrics_winners[metric] = {
                    "model": best_model,
                    "value": self._format_value(metric, best_value)
                }

        return {
            "title": self.title,
            "description": self.description,
            "comparison_id": self.data.get("comparison_id"),
            "timestamp": self.data.get("timestamp"),
            "prompt": self.data.get("prompt"),
            "models": models,
            "responses": responses,
            "metrics_winners": metrics_winners
        }

    def _get_all_metrics(self) -> List[str]:
        """Get all unique metrics from the data."""
        metrics = set()
        for model_data in self.data.get("results", {}).values():
            if "metrics" in model_data:
                metrics.update(model_data["metrics"].keys())
        return sorted(list(metrics))

    def export(self,
              format: str = "html",
              output_path: Optional[Union[str, Path]] = None,
              metrics: Optional[List[str]] = None) -> str:
        """
        Export the table in the specified format.

        Args:
            format: Output format ('html', 'csv', 'markdown', 'json')
            output_path: Path to save the table (default: don't save)
            metrics: List of metrics to include (default: all metrics)

        Returns:
            String representation of the table or path to saved file
        """
        if not self.data:
            raise ValueError("No data to render. Load data first with from_comparison_result()")

        # Generate the metrics table
        table = self.generate_metrics_table(metrics)

        # Format based on requested output
        if format == "json":
            output = json.dumps(table, indent=2)
        elif format == "csv":
            output = self._to_csv(table)
        elif format == "markdown":
            output = self._to_markdown(table)
        else:  # html is default
            output = self._to_html(table)

        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)

            with open(path, "w") as f:
                f.write(output)

            return str(path)

        return output

    def _to_csv(self, table: List[Dict[str, str]]) -> str:
        """Convert table to CSV format."""
        if not table:
            return ""

        # Get all column names
        columns = list(table[0].keys())

        # Use string buffer for CSV writing
        import io
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)

        return output.getvalue()

    def _to_markdown(self, table: List[Dict[str, str]]) -> str:
        """Convert table to Markdown format."""
        if not table:
            return ""

        # Get all column names
        columns = list(table[0].keys())

        # Build the markdown table
        md = []

        # Header row
        md.append("| " + " | ".join(columns) + " |")

        # Separator row
        md.append("| " + " | ".join(["---"] * len(columns)) + " |")

        # Data rows
        for row in table:
            md.append("| " + " | ".join([str(row.get(col, "")) for col in columns]) + " |")

        return "\n".join(md)

    def _to_html(self, table: List[Dict[str, str]]) -> str:
        """Convert table to HTML format."""
        if not table:
            return "<table></table>"

        # Get all column names
        columns = list(table[0].keys())

        # Build the HTML table
        html = ["<table>"]

        # Header row
        html.append("  <thead>")
        html.append("    <tr>")
        for col in columns:
            html.append(f"      <th>{col}</th>")
        html.append("    </tr>")
        html.append("  </thead>")

        # Data rows
        html.append("  <tbody>")
        for row in table:
            html.append("    <tr>")
            for col in columns:
                html.append(f"      <td>{row.get(col, '')}</td>")
            html.append("    </tr>")
        html.append("  </tbody>")

        html.append("</table>")

        return "\n".join(html)