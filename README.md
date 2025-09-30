# Ollama Benchmark

A modern benchmarking tool for Ollama language models built with FastAPI.

## Features

- 🚀 Benchmark multiple Ollama models simultaneously
- 📊 Visualize performance metrics with charts
- 🔍 Compare response quality and speed
- 💾 Store and retrieve benchmark history
- 📱 Responsive design for desktop and mobile
- ⚡ Built with FastAPI for high performance
- 📝 Comprehensive logging with request tracing
- 🧩 Implemented with design patterns for maintainability
- 🔄 Connection pooling for efficient API communication
- 🧪 Test-driven development approach

## Screenshots

(Screenshots will be added once the application is running)

## Requirements

- Python 3.9 or higher
- [Ollama](https://ollama.ai) installed and running
- The models you want to benchmark should be pulled into Ollama

## Installation

### Using Poetry (recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/ollama-benchmark.git
cd ollama-benchmark

# Install dependencies
poetry install

# Run the application
poetry run uvicorn app.main:app --reload
```

### Using pip

```bash
# Clone the repository
git clone https://github.com/yourusername/ollama-benchmark.git
cd ollama-benchmark

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the application
uvicorn app.main:app --reload
```

## Usage

1. Make sure Ollama is running locally (default: http://localhost:11434)
2. Start the application with `uvicorn app.main:app --reload`
3. Open your browser at http://localhost:8000
4. Enter a prompt and select the models you want to benchmark
5. View and compare the results

## Development

### Project Structure

```
ollama-benchmark/
├── app/
│   ├── api/             # API endpoints
│   ├── core/            # Core functionality
│   │   ├── logger.py    # Comprehensive logging utility
│   │   ├── patterns.py  # Design pattern implementations
│   │   ├── benchmarking.py  # Benchmarking utilities
│   │   └── ollama_client.py  # Ollama API client
│   ├── db/              # Database models (future)
│   ├── models/          # Pydantic models
│   ├── static/          # Static files (CSS, JS)
│   ├── templates/       # HTML templates
│   └── main.py          # Application entry point
├── benchmark_results/   # Stored benchmark results
├── docs/                # Comprehensive documentation
├── tests/               # Unit tests
│   ├── test_api/        # API endpoint tests
│   ├── test_core/       # Core functionality tests
│   └── utils/           # Test utilities
├── work-efforts/        # Structured work effort tracking
│   ├── active/          # Current ongoing work efforts
│   ├── completed/       # Finished work efforts
│   ├── templates/       # Work effort templates
│   └── scripts/         # Automation scripts
├── .cursor/rules/       # Coding standards and guidelines
├── pyproject.toml       # Dependencies
├── devlog.md            # Development log
└── README.md            # This file
```

### Design Patterns

The application implements several design patterns for maintainability and extensibility:

- **Singleton**: Used for shared service instances like the OllamaClient
- **Factory**: Allows creation of different benchmark strategies
- **Observer**: Implements event-driven architecture for async operations
- **Strategy**: Enables interchangeable algorithms for different benchmarking approaches

### Logging

The application includes a comprehensive logging system with:

- Request ID tracking for traceability across components
- Structured log format with timestamps and context
- Performance monitoring of critical operations
- Multiple log levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- Console and file output

### Work Efforts Tracking System

Manage development clearly and effectively with our Obsidian-inspired Work Efforts system.

#### Creating New Work Efforts

Navigate to `work-efforts/scripts/` and run:
```bash
python new_work_effort.py
```

#### Folder Structure

- `active/`: Current ongoing work efforts.
- `completed/`: Finished or archived work efforts.
- `templates/`: Markdown templates used to create new work efforts.
- `scripts/`: Automation scripts for ease of use.

This ensures consistent formatting, tracking, and visibility into the project's development workflow.

### Running Tests

```bash
# Run all tests
poetry run pytest

# Run with coverage report
poetry run pytest --cov=app

# Run specific test file
poetry run pytest tests/test_ollama_client.py
```

## API Documentation

The API documentation is automatically generated and available at http://localhost:8000/docs when the application is running.

Key endpoints:

- `POST /api/benchmark/run`: Run a benchmark with specified models and prompt
- `GET /api/benchmark/history`: Get benchmark history
- `GET /api/benchmark/detail/{benchmark_id}`: Get detailed results for a specific benchmark
- `GET /api/benchmark/models`: Get list of available models

## Contributing

Contributions are welcome! Please follow these steps:

1. Check the development plan in `docs/development_plan.md`
2. Write tests first (TDD approach)
3. Implement the feature or fix
4. Ensure all tests pass and code follows project guidelines
5. Submit a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [Ollama](https://ollama.ai) for making local LLMs accessible
- [FastAPI](https://fastapi.tiangolo.com/) for the amazing web framework
- [Chart.js](https://www.chartjs.org/) for visualization
