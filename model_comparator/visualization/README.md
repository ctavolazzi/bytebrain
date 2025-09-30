# Model Comparator Visualization Package

This package provides visualization tools for the ByteBrain Model Comparator system. It enables creating visual representations of model comparison data in various formats.

## Components

### ComparisonChart

The `ComparisonChart` class generates visual chart data for comparing model metrics:

```python
from model_comparator.visualization import ComparisonChart

# Create a chart instance
chart = ComparisonChart(title="Performance Comparison", chart_type="bar")

# Load data from a comparison result
chart.from_comparison_result(comparison_result)

# Render the chart to a file
chart.render(
    metrics=["response_time", "token_count"],
    output_path="charts/comparison.json",
    format="json"
)
```

### ComparisonTable

The `ComparisonTable` class creates tabular representations of model comparison data:

```python
from model_comparator.visualization import ComparisonTable

# Create a table instance
table = ComparisonTable(title="Model Metrics")

# Load data from a comparison result
table.from_comparison_result(comparison_result)

# Create a custom formatter
table.add_formatter("latency", lambda x: f"{x*1000:.0f} ms")

# Export the table in different formats
table.export(format="html", output_path="tables/comparison.html")
table.export(format="markdown", output_path="tables/comparison.md")
table.export(format="csv", output_path="tables/comparison.csv")

# Generate a comparison overview
overview = table.generate_comparison_overview()
```

## Supported Formats

### Chart Formats
- JSON (default)
- HTML (placeholder implementation)

### Table Formats
- HTML
- Markdown
- CSV
- JSON

## Custom Formatters

You can add custom formatters for specific metrics:

```python
# Add a custom formatter for GPU utilization
table.add_formatter("gpu_utilization", lambda x: f"{x*100:.1f}%")
```

## Integration with CLI

The visualization components are integrated with the ModelComparatorCLI:

```bash
# Run a comparison and generate visualizations
python model_comparator_cli.py --topic "Quantum Computing" --viz-format "html,csv,json"
```

## Extending the System

### Adding New Chart Types

To add a new chart type:

1. Update the `_validate_chart_type` method in ComparisonChart
2. Add specific logic for the new chart type in the `render` method

### Adding New Export Formats

To add a new export format:

1. Update the `export` method in ComparisonTable
2. Add a new conversion method (e.g., `_to_pdf`)
3. Implement the format-specific logic