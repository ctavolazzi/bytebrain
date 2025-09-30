#!/usr/bin/env python3
"""
Run script for the Ollama Benchmark application.
This script starts the FastAPI application with uvicorn.
"""

import uvicorn
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get port from environment variable or use default
PORT = int(os.getenv("PORT", "8000"))
HOST = os.getenv("HOST", "0.0.0.0")
RELOAD = os.getenv("RELOAD", "true").lower() == "true"

if __name__ == "__main__":
    print(f"Starting Ollama Benchmark on http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop")

    uvicorn.run(
        "app.main:app",
        host=HOST,
        port=PORT,
        reload=RELOAD
    )