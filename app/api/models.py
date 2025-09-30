"""Models API endpoints."""

from fastapi import APIRouter, HTTPException, Depends
from typing import List, Dict, Any

from app.core.ollama_client import OllamaClient, OllamaError

router = APIRouter()

# Dependency to get an OllamaClient instance
def get_ollama_client() -> OllamaClient:
    return OllamaClient()

@router.get("/list")
async def list_models(client: OllamaClient = Depends(get_ollama_client)):
    """List all available models from Ollama."""
    try:
        models = await client.list_models()
        return {"models": models}
    except OllamaError as e:
        raise HTTPException(
            status_code=e.status_code if e.status_code else 500,
            detail=f"Ollama API error: {e.message}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing models: {str(e)}")

@router.get("/details/{model_name}")
async def get_model_details(model_name: str, client: OllamaClient = Depends(get_ollama_client)):
    """Get detailed information about a specific model."""
    try:
        models = await client.list_models()
        for model in models:
            if model.get("name") == model_name:
                return model

        # If the model wasn't found
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    except OllamaError as e:
        raise HTTPException(
            status_code=e.status_code if e.status_code else 500,
            detail=f"Ollama API error: {e.message}"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model details: {str(e)}")

@router.get("/recommended")
def get_recommended_models():
    """Get a list of recommended models for benchmarking."""
    # These are just example recommendations
    return {
        "recommended_models": [
            {
                "name": "llama3.2",
                "description": "Meta's Llama 3.2 model",
                "size": "8B",
                "family": "Llama"
            },
            {
                "name": "wizardlm2",
                "description": "WizardLM 2 - powerful instruction-following model",
                "size": "7B",
                "family": "Wizard"
            },
            {
                "name": "nemotron-mini",
                "description": "NVIDIA's Nemotron Mini model",
                "size": "8B",
                "family": "Nemotron"
            },
            {
                "name": "codellama",
                "description": "Code specialized Llama model",
                "size": "7B",
                "family": "Llama"
            },
            {
                "name": "phi3",
                "description": "Microsoft's Phi-3 model",
                "size": "3.8B",
                "family": "Phi"
            }
        ]
    }