"""
Visualization components for the ModelComparator.

This package provides tools for visualizing model comparison results,
including charts, tables, and exportable reports.
"""

from importlib.metadata import version, PackageNotFoundError

# Define package metadata
__author__ = "ByteBrain Team"

# Get version from pyproject.toml if available
try:
    __version__ = version("model_comparator")
except PackageNotFoundError:
    __version__ = "0.1.0"  # Default development version

# Import submodules for easy access
from .charts import ComparisonChart
from .tables import ComparisonTable

# Define public API
__all__ = [
    "ComparisonChart",
    "ComparisonTable",
]