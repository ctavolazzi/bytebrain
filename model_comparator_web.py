#!/usr/bin/env python3
"""
Run the ModelComparator web interface.

This script starts a Flask development server for the ModelComparator
web interface, allowing users to run comparisons and view results
through a browser.
"""

import os
import sys
import argparse
from pathlib import Path

from model_comparator.web.app import app

def main():
    """Run the web interface."""
    parser = argparse.ArgumentParser(description="ModelComparator Web Interface")
    parser.add_argument("--host", default="127.0.0.1", help="Host to run the server on")
    parser.add_argument("--port", type=int, default=5000, help="Port to run the server on")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode")
    parser.add_argument("--results-dir", default="comparison_results",
                        help="Directory to store comparison results")

    args = parser.parse_args()

    # Set results directory
    os.environ["RESULTS_DIR"] = args.results_dir

    # Create results directory if it doesn't exist
    Path(args.results_dir).mkdir(exist_ok=True, parents=True)

    # Run the Flask app
    app.run(host=args.host, port=args.port, debug=args.debug)

if __name__ == "__main__":
    main()