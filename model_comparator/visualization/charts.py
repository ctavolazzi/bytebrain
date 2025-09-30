"""
Chart generation for model comparisons.

This module provides classes for creating visual charts that compare
metrics and responses between different models.
"""

from typing import Dict, List, Any, Optional, Union
import json
from pathlib import Path
import datetime


class ComparisonChart:
    """
    Creates visual charts for comparing model performance metrics.

    This class generates various chart types (bar charts, line charts, etc.)
    to visualize the differences in model performance metrics.
    """

    def __init__(self,
                 title: str = "Model Comparison",
                 description: Optional[str] = None,
                 chart_type: str = "bar"):
        """
        Initialize a new chart generator.

        Args:
            title: Chart title
            description: Optional chart description
            chart_type: Type of chart to generate ('bar', 'line', etc.)
        """
        self.title = title
        self.description = description
        self.chart_type = chart_type
        self.data: Dict[str, Any] = {}
        self._validate_chart_type()

    def _validate_chart_type(self) -> None:
        """Validate the chart type."""
        valid_types = ["bar", "line", "radar", "scatter", "heatmap"]
        if self.chart_type not in valid_types:
            raise ValueError(
                f"Invalid chart type: {self.chart_type}. "
                f"Must be one of: {', '.join(valid_types)}"
            )

    def from_comparison_result(self, result: Dict[str, Any]) -> "ComparisonChart":
        """
        Load data from a comparison result.

        Args:
            result: Dictionary containing comparison results

        Returns:
            Self for method chaining
        """
        if "results" not in result:
            raise ValueError("Invalid comparison result format: missing 'results' key")

        # Extract metrics for each model
        metrics_by_model: Dict[str, Dict[str, float]] = {}
        for model_name, model_data in result["results"].items():
            if "metrics" in model_data:
                metrics_by_model[model_name] = model_data["metrics"]

        self.data = {
            "comparison_id": result.get("comparison_id", "unknown"),
            "timestamp": result.get("timestamp", datetime.datetime.now().isoformat()),
            "prompt": result.get("prompt", ""),
            "metrics_by_model": metrics_by_model
        }

        return self

    def render(self,
               metrics: Optional[List[str]] = None,
               output_path: Optional[Union[str, Path]] = None,
               format: str = "html") -> str:
        """
        Render the chart to the specified format.

        Args:
            metrics: List of metrics to include (default: all metrics)
            output_path: Path to save the chart (default: don't save)
            format: Output format ('html', 'svg', 'png', 'json')

        Returns:
            String representation of the chart data or path to saved file
        """
        if not self.data:
            raise ValueError("No data to render. Load data first with from_comparison_result()")

        # For now, just return a JSON representation of the data
        # In a real implementation, this would generate actual charts
        output = self._prepare_chart_data(metrics)

        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)

            with open(path, "w") as f:
                if format == "json":
                    json.dump(output, f, indent=2)
                else:
                    # Placeholder for actual chart rendering
                    f.write(f"Chart data: {json.dumps(output, indent=2)}")

            return str(path)

        return json.dumps(output, indent=2)

    def _prepare_chart_data(self, metrics: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Prepare data for chart rendering.

        Args:
            metrics: List of metrics to include

        Returns:
            Dictionary with prepared chart data
        """
        metrics_by_model = self.data.get("metrics_by_model", {})

        # If no metrics specified, use all available metrics
        if not metrics:
            # Find all unique metrics across all models
            metrics = set()
            for model_metrics in metrics_by_model.values():
                metrics.update(model_metrics.keys())
            metrics = sorted(list(metrics))

        # Prepare data in a chart-friendly format
        chart_data = {
            "title": self.title,
            "description": self.description,
            "chart_type": self.chart_type,
            "labels": list(metrics_by_model.keys()),  # Model names
            "metrics": metrics,
            "datasets": []
        }

        # Create a dataset for each metric
        for metric in metrics:
            dataset = {
                "label": metric,
                "data": [metrics_by_model.get(model, {}).get(metric, 0)
                         for model in chart_data["labels"]]
            }
            chart_data["datasets"].append(dataset)

        return chart_data