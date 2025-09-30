#!/usr/bin/env python3
"""
Model Comparator CLI Script.

A command-line tool for comparing multiple LLMs using the same prompt.
"""

import json
import os
from model_comparator.cli import ModelComparatorCLI

# Default configuration path
CONFIG_PATH = "config.json"


def load_config(config_path=CONFIG_PATH):
    """Load configuration from the config file."""
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"Error: Could not parse {config_path}. Using default configuration.")

    # Default configuration
    return {
        "models": ["llama3.2", "wizardlm2"],
        "prompt_template": "Explain the concept of {topic} in simple terms.",
        "metrics": ["response_time", "token_count", "memory_usage"],
        "output_dir": "comparison_results"
    }


def main():
    """Main entry point for the script."""
    # Load configuration
    config = load_config()

    # Create and run the CLI
    cli = ModelComparatorCLI(config)
    cli.parse_and_run()


if __name__ == "__main__":
    main()